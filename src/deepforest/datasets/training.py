"""Dataset model for object detection tasks."""

import os
from abc import abstractmethod
from collections.abc import Iterable
from typing import Any

import cv2
import kornia.augmentation as K
import numpy as np
import pandas as pd
import shapely
import torch
import torchvision
from kornia.constants import DataKey
from PIL import Image
from torch.utils.data import (
    BatchSampler,
    Dataset,
    Sampler,
    SequentialSampler,
)
from torchvision.datasets import ImageFolder

from deepforest import utilities
from deepforest.augmentations import get_transform


class TrainingDataset(Dataset):
    _data_keys = [DataKey.IMAGE, DataKey.BBOX_XYXY]

    def __init__(
        self,
        csv_file,
        root_dir,
        *,
        transforms=None,
        augmentations=None,
        label_dict=None,
        preload_images=False,
        validate_coordinates=True,
    ):
        """
        Args:
            csv_file (str): Path to the CSV file containing annotations.
            root_dir (str): Directory containing all referenced images.
            transform (callable, optional): Function applied to each sample (e.g., image and target). Defaults to None.
            label_dict (dict[str, int]): Mapping from string labels in the CSV to integer class IDs (e.g., {"Tree": 0}).
            augmentations (str | list | dict, optional): Augmentation configuration.
            preload_images (bool): If True, preload all images into memory. Defaults to False.
            validate_coordinates (bool): If True, check that all annotation coordinates fall
                within image bounds before training. Defaults to True.
        """
        self.annotations = utilities.read_file(csv_file, root_dir=root_dir)
        self.root_dir = root_dir

        # Initialize label_dict with default if None
        if label_dict is None:
            label_dict = {"Tree": 0}
        self.label_dict = label_dict

        if transforms is None:
            self.transform = get_transform(
                augmentations=augmentations, data_keys=self._data_keys
            )
        else:
            if not isinstance(transforms, K.AugmentationSequential):
                raise ValueError(
                    "User-supplied dataset transform must be a kornia AugmentationSequential object."
                )
            self.transform = transforms

        self.image_names = self.annotations.image_path.unique()
        self.preload_images = preload_images

        self._validate_labels()
        if validate_coordinates:
            self._validate_coordinates()

        #
        self.positive_indices, self.negative_indices = (
            self._build_annotation_index_pools()
        )

        # Pin data to memory if desired
        if self.preload_images:
            print("Pinning dataset to GPU memory")
            self.image_dict = {}
            for idx, _ in enumerate(self.image_names):
                self.image_dict[idx] = self.load_image(idx)

    def _validate_labels(self) -> None:
        """Validate that all labels in annotations exist in label_dict.

        Raises:
            ValueError: If any label in annotations is missing from label_dict
        """
        csv_labels = self.annotations["label"].unique()
        missing_labels = [label for label in csv_labels if label not in self.label_dict]

        if missing_labels:
            raise ValueError(
                f"Labels {missing_labels} are missing from label_dict. "
                f"Please ensure all labels in the annotations exist as keys in label_dict."
            )

    @abstractmethod
    def _validate_coordinates(self) -> None:
        """Validate geometries in the annotation data.

        Must be overidden by child classes to implement task-specific
        checks (e.g., boxes vs points).

        Should raise ValueError with details if any invalid geometries
        are found.
        """

    def _build_annotation_index_pools(self) -> tuple[list[int], list[int]]:
        """Split dataset indices into annotated (positive) and empty (negative)
        images."""
        if "geometry" in self.annotations.columns:
            geoms = self.annotations["geometry"].to_numpy()
            if len(geoms) and isinstance(geoms[0], str):
                geoms = shapely.from_wkt(geoms)
            row_totals = np.nan_to_num(shapely.bounds(geoms)).sum(axis=1)
        else:
            row_totals = (
                self.annotations[["xmin", "ymin", "xmax", "ymax"]].sum(axis=1).to_numpy()
            )

        # If no empty frames, just return the positives and empty list
        if not (row_totals == 0).any():
            return list(range(len(self.image_names))), []

        totals = (
            self.annotations.assign(_row_totals=row_totals)
            .groupby("image_path", sort=False)["_row_totals"]
            .sum()
        )
        aligned = totals.loc[list(self.image_names)].to_numpy() == 0
        positives = np.flatnonzero(~aligned).tolist()
        negatives = np.flatnonzero(aligned).tolist()
        return positives, negatives

    def __len__(self) -> int:
        """Dataset length is the number of unique images."""
        return len(self.image_names)

    def collate_fn(self, batch) -> tuple:
        """Collate function for DataLoader."""
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        image_names = [item[2] for item in batch]

        return images, targets, image_names

    def load_image(self, idx) -> np.typing.NDArray[np.float32]:
        """Load image from disk and convert to float32 numpy array in [0,
        1]."""
        img_name = os.path.join(self.root_dir, self.image_names[idx])
        image = np.array(Image.open(img_name).convert("RGB")) / 255
        image = image.astype("float32")
        return image

    @abstractmethod
    def annotations_for_path(self, image_path, return_tensor=False) -> Any:
        """Construct target dictionary for a given image path, optionally
        convert to tensor."""

    @abstractmethod
    def __getitem__(self, index) -> tuple:
        """Return a single item from the dataset."""
        pass


class BalancedDetectionBatchSampler(BatchSampler):
    """Batch sampler that fixes the fraction of annotated vs hard-negative
    images.

    One epoch covers each positive dataset index once per rank, shuffled
    with ``torch.randperm`` over ``positive_indices``. Negatives are
    drawn at random with replacement each batch.

    PyTorch Lightning reinstantiates batch samplers with a ``sampler``
    sized to ``len(dataset)`` (e.g. ``DistributedSampler``). That index
    range does not match ``positive_indices`` positions, so
    ``self.sampler`` is **not** used when building batches; only
    ``positive_indices`` and ``negative_indices`` are. The ``sampler``
    and ``drop_last`` arguments remain on ``__init__`` so Lightning can
    inject values without type errors.
    """

    def __init__(
        self,
        positive_indices: list[int],
        negative_indices: list[int],
        batch_size: int,
        positive_batch_fraction: float,
        sampler: Sampler[int] | Iterable[int] | None = None,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ):
        if not 0 < positive_batch_fraction <= 1:
            raise ValueError(
                "positive_batch_fraction must be in (0, 1], "
                f"got {positive_batch_fraction}"
            )
        if not positive_indices:
            raise ValueError("positive_indices must not be empty")
        if not negative_indices:
            raise ValueError("negative_indices must not be empty")

        if sampler is None:
            sampler = SequentialSampler(range(len(positive_indices)))

        super().__init__(sampler, batch_size=batch_size, drop_last=drop_last)

        self.positive_indices = positive_indices
        self.negative_indices = negative_indices
        self.positive_batch_fraction = positive_batch_fraction
        self.generator = generator

        self.n_positive = min(
            batch_size, max(1, round(batch_size * positive_batch_fraction))
        )
        self.n_negative = batch_size - self.n_positive

    def __len__(self) -> int:
        n_items = len(self.positive_indices)
        if self.drop_last:
            return n_items // self.n_positive
        return math.ceil(n_items / self.n_positive)

    def __iter__(self):
        n_pos = len(self.positive_indices)
        perm = torch.randperm(n_pos, generator=self.generator).tolist()
        pos_pool = [self.positive_indices[j] for j in perm]
        pos_i = 0

        for _ in range(len(self)):
            batch = []
            for _ in range(self.n_positive):
                batch.append(pos_pool[pos_i % n_pos])
                pos_i += 1

            neg_draws = torch.randint(
                len(self.negative_indices),
                (self.n_negative,),
                generator=self.generator,
            )
            batch.extend(self.negative_indices[i] for i in neg_draws.tolist())
            yield batch


class BoxDataset(TrainingDataset):
    """Dataset for object detection with bounding boxes."""

    def _validate_coordinates(self) -> None:
        """Validate that all bounding box coordinates occur within the
        image."""
        errors = []

        unique_images = self.annotations["image_path"].unique()
        image_dims = {}

        for img_path_rel in unique_images:
            full_path = os.path.join(self.root_dir, img_path_rel)
            try:
                with Image.open(full_path) as img:
                    image_dims[img_path_rel] = img.size
            except Exception as e:
                errors.append(f"Failed to open image {full_path}: {e}")

        if errors:
            raise ValueError("\n".join(errors))

        self.annotations["_img_width"] = self.annotations["image_path"].map(
            lambda x: image_dims.get(x, (0, 0))[0]
        )
        self.annotations["_img_height"] = self.annotations["image_path"].map(
            lambda x: image_dims.get(x, (0, 0))[1]
        )

        if not {"xmin", "ymin", "xmax", "ymax"}.issubset(self.annotations.columns):
            bounds = self.annotations["geometry"].apply(lambda x: x.bounds).tolist()
            bounds_df = pd.DataFrame(
                bounds,
                columns=["xmin", "ymin", "xmax", "ymax"],
                index=self.annotations.index,
            )
            self.annotations = pd.concat([self.annotations, bounds_df], axis=1)
            working_df = self.annotations
        else:
            working_df = self.annotations

        cols = ["xmin", "ymin", "xmax", "ymax"]

        # All coordinates equal to zero is how we code empty frames.
        # These are valid coordinates even though they would fail other checks.
        empty_mask = (working_df[cols] == 0).all(axis=1)

        neg_mask = (working_df[cols] < 0).any(axis=1)

        oob_mask = (working_df["xmax"] > working_df["_img_width"]) | (
            working_df["ymax"] > working_df["_img_height"]
        )

        bad_mask = (neg_mask | oob_mask) & (~empty_mask)

        if bad_mask.any():
            bad_rows = working_df[bad_mask]

            report = bad_rows[["image_path", "xmin", "ymin", "xmax", "ymax"]]

            errors.append(
                f"Found {len(bad_rows)} invalid bounding boxes (negative or out-of-bounds):\n{report.to_string()}"
            )

        self.annotations.drop(columns=["_img_width", "_img_height"], inplace=True)

        if errors:
            raise ValueError("\n".join(errors))

    def filter_boxes(self, boxes, labels, width, height, min_size=1):
        """Clamp boxes to image bounds and filter by minimum dimension.

        Args:
            boxes (torch.Tensor): Bounding boxes of shape (N, 4) in xyxy format.
            labels (torch.Tensor): Labels of shape (N,).
            width (int): Image width in pixels.
            height (int): Image height in pixels.
            min_size (int): Minimum box width/height in pixels. Defaults to 1.

        Returns:
            tuple: A tuple of (filtered_boxes, filtered_labels)
        """
        # Clamp boxes to image bounds
        boxes[:, 0] = torch.clamp(boxes[:, 0], min=0, max=width)  # x1
        boxes[:, 1] = torch.clamp(boxes[:, 1], min=0, max=height)  # y1
        boxes[:, 2] = torch.clamp(boxes[:, 2], min=0, max=width)  # x2
        boxes[:, 3] = torch.clamp(boxes[:, 3], min=0, max=height)  # y2

        # Filter boxes with minimum size
        width = boxes[:, 2] - boxes[:, 0]
        height = boxes[:, 3] - boxes[:, 1]
        valid_mask = (width >= min_size) & (height >= min_size)

        return boxes[valid_mask], labels[valid_mask]

    def annotations_for_path(self, image_path, return_tensor=False) -> dict:
        """Construct target dictionary for a given image path, optionally
        convert to tensor.

        Args:
            image_path (str): Path to image, expected to be in dataframe
            return_tensor (bool): If true, convert fields from numpy to tensor

        Returns:
            target dictionary with boxes and labels entries
        """
        image_annotations = self.annotations[self.annotations.image_path == image_path]
        targets = {}

        if "geometry" in image_annotations.columns:
            # Handle both shapely geometry objects and WKT strings
            targets["boxes"] = np.array(
                [
                    x.bounds if hasattr(x, "bounds") else shapely.wkt.loads(x).bounds
                    for x in image_annotations.geometry
                ]
            ).astype("float32")
        else:
            targets["boxes"] = image_annotations[
                ["xmin", "ymin", "xmax", "ymax"]
            ].values.astype("float32")

        # Labels need to be encoded
        targets["labels"] = image_annotations.label.apply(
            lambda x: self.label_dict[x]
        ).values.astype(np.int64)

        if return_tensor:
            for k, v in targets.items():
                targets[k] = torch.from_numpy(v)

        return targets

    def __getitem__(self, idx) -> tuple:
        # Read image if not in memory
        if self.preload_images:
            image = self.image_dict[idx]
        else:
            image = self.load_image(idx)

        targets = self.annotations_for_path(self.image_names[idx])

        # If image has no annotations, add a dummy
        if np.sum(targets["boxes"]) == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros(0, dtype=np.int64)
            targets = {"boxes": boxes, "labels": labels}

        # Apply augmentations
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        boxes_tensor = torch.from_numpy(targets["boxes"]).unsqueeze(0).float()
        augmented_image, augmented_boxes = self.transform(image_tensor, boxes_tensor)

        # Convert boxes to tensor
        image = augmented_image.squeeze(0)
        boxes = augmented_boxes.squeeze(0)
        labels = torch.from_numpy(targets["labels"].astype(np.int64))

        # Filter invalid boxes after augmentation
        # Since the augmentation operation may change image size, we take the smallest
        # of the source and transformed dimensions assuming that padding is always the
        # last operation in the pipeline.
        boxes, labels = self.filter_boxes(
            boxes,
            labels,
            width=min(image_tensor.shape[3], image.shape[2]),
            height=min(image_tensor.shape[2], image.shape[1]),
        )

        # Edge case if all labels were augmented away, keep the image
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)

        targets = {"boxes": boxes, "labels": labels}

        return image, targets, self.image_names[idx]


class PointDataset(TrainingDataset):
    """Dataset for point detection tasks."""

    _data_keys = [DataKey.IMAGE, DataKey.KEYPOINTS]

    def __init__(
        self,
        csv_file,
        root_dir,
        *,
        transforms=None,
        augmentations=None,
        label_dict=None,
        preload_images=False,
        validate_coordinates=True,
        density_sigma=4.0,
        output="centroid",
    ):
        """This dataset class returns keypoint annotations in one of two common
        formats.

        If the output parameter is set to "centroid", each target is a dictionary with "points"
        and "labels" entries. The "points" entry is a tensor of shape (N, 2) containing the xy
        coordinates of each point, and the "labels" entry is a tensor of shape (N,)
        containing the class label for each point.

        If the output parameter is set to "density", each target is a dictionary with only a "labels" entry.
        In this case, "labels" is a tensor of shape (num_classes, H, W) representing a class-wise density map.
        The map is count-normalized so that each channel sums to the number of points of that class.

        Args:
            csv_file (str): Path to the CSV file containing annotations.
            root_dir (str): Directory containing all referenced images.
            transform (callable, optional): Function applied to each sample (e.g., image and target). Defaults to None.
            label_dict (dict[str, int]): Mapping from string labels in the CSV to integer class IDs (e.g., {"Tree": 0}).
            augmentations (str | list | dict, optional): Augmentation configuration.
            preload_images (bool): If True, preload all images into memory. Defaults to False.
            validate_coordinates (bool): If True, check that all annotation coordinates fall
                within image bounds. Defaults to True.
            density_sigma (float): Standard deviation of the Gaussian kernel for density map generation. Defaults to 4.0.
            output (str): Output format, either "centroid" for point coordinates or "density" for Gaussian density maps. Defaults to "centroid".
        """
        super().__init__(
            csv_file=csv_file,
            root_dir=root_dir,
            transforms=transforms,
            augmentations=augmentations,
            label_dict=label_dict,
            preload_images=preload_images,
            validate_coordinates=validate_coordinates,
        )

        self.density_sigma = density_sigma

        if output not in ["centroid", "density"]:
            raise ValueError(
                f"Invalid output type: {output}. Supported options are 'centroid' and 'density'."
            )
        self.output = output

    def _validate_coordinates(self) -> None:
        """Validate that all points occur within the image.

        Raises:
            ValueError: If any point occurs outside the image
        """
        errors = []
        for _idx, row in self.annotations.iterrows():
            img_path = os.path.join(self.root_dir, row["image_path"])
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception as e:
                errors.append(f"Failed to open image {img_path}: {e}")
                continue

            # Extract point coordinates (use centroid so boxes/polygons also work)
            centroid = row["geometry"].centroid
            x, y = centroid.x, centroid.y

            # All coordinates equal to zero is how we code empty frames.
            if x == 0 and y == 0:
                continue

            # Check if point is valid
            oob_issues = []
            if x < 0:
                oob_issues.append(f"x ({x}) < 0")
            if x > width:
                oob_issues.append(f"x ({x}) > image width ({width})")
            if y < 0:
                oob_issues.append(f"y ({y}) < 0")
            if y > height:
                oob_issues.append(f"y ({y}) > image height ({height})")

            if oob_issues:
                errors.append(
                    f"Point, ({x}, {y}) exceeds image dimensions, ({width}, {height}). Issues: {', '.join(oob_issues)}."
                )

        if errors:
            raise ValueError("\n".join(errors))

    def filter_points(self, points, labels, width, height) -> tuple:
        """Filter points to be within the image.

        Args:
            points (torch.Tensor): Points of shape (N, 2) in xy format.
            labels (torch.Tensor): Labels of shape (N,).
            width (int): Image width in pixels.
            height (int): Image height in pixels.

        Returns:
            tuple: A tuple of (filtered_points, filtered_labels)
        """
        valid_mask = (
            (points[:, 0] >= 0)
            & (points[:, 0] <= width)
            & (points[:, 1] >= 0)
            & (points[:, 1] <= height)
        )

        return points[valid_mask], labels[valid_mask]

    def annotations_for_path(self, image_path, return_tensor=False) -> dict:
        """Construct target dictionary for a given image path, optionally
        convert to tensor.

        Args:
            image_path (str): Path to image, expected to be in dataframe
            return_tensor (bool): If true, convert fields from numpy to tensor

        Returns:
            target dictionary with points and labels entries
        """
        image_annotations = self.annotations[self.annotations.image_path == image_path]
        targets = {}

        if "geometry" in image_annotations.columns:
            # Handle both shapely geometry objects and WKT strings
            targets["points"] = np.array(
                [
                    x.centroid.coords[0]
                    if hasattr(x, "centroid")
                    else shapely.wkt.loads(x).centroid.coords[0]
                    for x in image_annotations.geometry
                ]
            ).astype("float32")
        else:
            targets["points"] = image_annotations[["x", "y"]].values.astype("float32")

        # Labels need to be encoded
        targets["labels"] = image_annotations.label.apply(
            lambda x: self.label_dict[x]
        ).values.astype(np.int64)

        if return_tensor:
            for k, v in targets.items():
                targets[k] = torch.from_numpy(v)

        return targets

    def gaussian_density(self, points, labels, shape) -> torch.Tensor:
        """Convert points to a Gaussian density representation.

        Places a delta at each point location, applies a Gaussian blur with
        sigma=density_sigma, then count-normalizes each class channel so that
        channel.sum() == number of points of that class.

        Args:
            points (torch.Tensor): Points of shape (N, 2) in xy format.
            labels (torch.Tensor): Labels of shape (N,).
            shape (tuple): Image shape as (C, H, W).

        Returns:
            torch.Tensor: Density map of shape (num_classes, H, W)
        """
        if len(shape) == 3:
            _, H, W = shape
        elif len(shape) == 2:
            H, W = shape
        else:
            raise ValueError(
                f"image_shape must be length 2 (H, W) or 3 (C, H, W), got {shape}."
            )

        # torchvision gaussian_blur expects (C, H, W)
        num_classes = len(self.label_dict)
        density = torch.zeros((num_classes, H, W), dtype=torch.float32)

        if len(points) == 0:
            return density

        # Place a delta function for each point.
        for point, label in zip(points, labels, strict=True):
            r_x, r_y = round(point[0].item()), round(point[1].item())
            x, y = int(r_x), int(r_y)
            class_index = int(label.item())
            if 0 <= x < W and 0 <= y < H:
                density[class_index, y, x] = 1.0

        # Apply Gaussian blur; kernel size chosen to cover +-3*sigma without clipping tails.
        sigma = self.density_sigma
        kernel_size = int(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

        density = torchvision.transforms.functional.gaussian_blur(
            density, kernel_size=kernel_size, sigma=sigma
        )

        # Count-normalize each class channel so channel.sum() == num_points_in_class.
        for cls_idx in range(density.shape[0]):
            s = density[cls_idx].sum()
            if s > 0:
                n_cls = (labels == cls_idx).sum().item()
                density[cls_idx] = density[cls_idx] * (n_cls / s)

        return density

    def __getitem__(self, idx) -> tuple:
        """Returns a transformed data sample from the dataset.

        Returns:
            image (torch.Tensor): Image tensor of shape (C, H, W).
            targets (dict): Dictionary containing either:
                - 'points': Tensor of shape (N, 2) with point coordinates in xy format.
                - 'labels': Either a tensor of shape (N,) with class labels for 'centroid' output,
                            or a tensor of shape (num_classes, H, W) with density maps for 'density' output.
            image_name (str): The name of the image corresponding to the returned data.
        """
        # Read image if not in memory
        if self.preload_images:
            image = self.image_dict[idx]
        else:
            image = self.load_image(idx)

        targets = self.annotations_for_path(self.image_names[idx])

        # Dummy annotations for empty image
        if np.sum(targets["points"]) == 0:
            targets = {
                "points": np.zeros((0, 2), dtype=np.float32),
                "labels": np.zeros(0, dtype=np.int64),
            }

        # Apply augmentations
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        points_tensor = torch.from_numpy(targets["points"]).unsqueeze(0).float()
        augmented_image, augmented_points = self.transform(image_tensor, points_tensor)

        # Convert to tensor
        image = augmented_image.squeeze(0)
        points = augmented_points.squeeze(0)
        labels = torch.from_numpy(targets["labels"].astype(np.int64))

        # Filter out-of-bounds points after augmentation accounting for
        # potential size changes due to augmentation.
        points, labels = self.filter_points(
            points,
            labels,
            width=min(image_tensor.shape[3], image.shape[2]),
            height=min(image_tensor.shape[2], image.shape[1]),
        )

        # Edge case if all labels were augmented away, keep the image
        if len(points) == 0:
            points = torch.zeros((0, 2), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)

        if self.output == "density":
            # Mask is NHW for N classes.
            targets = {"labels": self.gaussian_density(points, labels, image.shape[1:])}
        elif self.output == "centroid":
            targets = {"points": points, "labels": labels}
        else:
            raise ValueError(
                f"Invalid output type: {self.output}. Supported options are 'centroid' and 'density'."
            )

        return image, targets, self.image_names[idx]


class PolygonDataset(TrainingDataset):
    _data_keys = [DataKey.IMAGE, DataKey.BBOX_XYXY, DataKey.MASK]

    def __init__(
        self,
        annotation_file,
        root_dir,
        transforms=None,
        augmentations=None,
        label_dict=None,
        preload_images=None,
        validate_coordinates=True,
    ):
        super().__init__(
            csv_file=annotation_file,
            root_dir=root_dir,
            transforms=transforms,
            augmentations=augmentations,
            label_dict=label_dict,
            preload_images=preload_images,
            validate_coordinates=validate_coordinates,
        )

    def _validate_coordinates(self) -> None:
        """Validate that all points occur within the image.

        Raises:
            ValueError: If any point occurs outside the image
        """
        errors = []
        for _, row in self.annotations.iterrows():
            img_path = os.path.join(self.root_dir, row["image_path"])
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
            except Exception as e:
                errors.append(f"Failed to open image {img_path}: {e}")
                continue

            self._validate_segmentation_coordinates(row, errors, img_path, width, height)
            self._validate_box_coordinates(row, errors, img_path, width, height)

        if errors:
            raise ValueError("\n".join(errors))

    def _validate_segmentation_coordinates(self, row, errors, img_path, width, height):
        coords = []
        oob_issues = []
        geom = row["geometry"]

        if geom.area == 0:
            errors.append(f"Polygon has zero area for image {img_path}")

        if not geom.is_valid:
            errors.append("Invalid polygon (self-intersecting)")

        if geom.geom_type == "Polygon":
            coords.extend(list(geom.exterior.coords))
        elif geom.geom_type == "MultiPolygon":
            for poly in geom.geoms:
                coords.extend(list(poly.exterior.coords))

        if len(set(coords)) < 3:
            errors.append("Polygon has fewer than 3 unique points")

        for x, y in coords:
            if x < 0:
                oob_issues.append(f"x ({x}) < 0")
            if x > width:
                oob_issues.append(f"x ({x}) > image width ({width})")
            if y < 0:
                oob_issues.append(f"y ({y}) < 0")
            if y > height:
                oob_issues.append(f"y ({y}) > image height ({height})")

            if oob_issues:
                errors.append(
                    f"Point, ({x}, {y}) exceeds image dimensions, ({width}, {height}) for {img_path}. Issues: {', '.join(oob_issues)}."
                )

    def _validate_box_coordinates(self, row, errors, img_path, width, height):
        xmin, ymin, xmax, ymax = row["xmin"], row["ymin"], row["xmax"], row["ymax"]
        oob_issues = []
        if xmin < 0:
            oob_issues.append(f"xmin ({xmin}) < 0")
        if xmax > width:
            oob_issues.append(f"xmax ({xmax}) > image width ({width})")
        if ymin < 0:
            oob_issues.append(f"ymin ({ymin}) < 0")
        if ymax > height:
            oob_issues.append(f"ymax ({ymax}) > image height ({height})")
        if oob_issues:
            errors.append(
                f"Box, ({xmin}, {ymin}, {xmax}, {ymax}) exceeds image dimensions, ({width}, {height}) for {img_path}. Issues: {', '.join(oob_issues)}."
            )

    def generate_mask(self, image_annotation, width, height):
        mask = np.zeros((height, width), dtype=np.uint8)
        geom = image_annotation["geometry"]

        if isinstance(geom, str):
            geom = shapely.wkt.loads(geom)

        # -------------------------
        # POLYGON
        # -------------------------
        if geom.geom_type == "Polygon":
            coords = np.array(geom.exterior.coords, dtype=np.int32)
            cv2.fillPoly(mask, [coords], color=255)

        # -------------------------
        # MULTIPOLYGON
        # -------------------------
        elif geom.geom_type == "MultiPolygon":
            for poly in geom.geoms:
                if not poly.is_empty:
                    coords = np.array(poly.exterior.coords, dtype=np.int32)
                    cv2.fillPoly(mask, [coords], color=255)
        return mask

    def annotations_for_path(self, image_name, image_path, return_tensor=False):
        try:
            print("opening image")
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception as e:
            print(f"Failed to open image {image_path}: {e}")
            return
        image_annotations = self.annotations[self.annotations.image_path == image_name]
        targets = {}
        boxes = []
        labels = []
        masks = []
        iscrowd = []
        area = []

        for _, ann in image_annotations.iterrows():
            boxes.append([ann["xmin"], ann["ymin"], ann["xmax"], ann["ymax"]])
            labels.append(self.label_dict[ann["label"]])
            mask = self.generate_mask(ann, width, height)
            masks.append(mask)
            iscrowd.append(ann["iscrowd"])
            area.append(ann["area"])

        if return_tensor:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            if len(masks) > 0:
                masks = np.stack(masks)
                masks = (masks > 0).astype(np.uint8)
                masks = torch.as_tensor(masks, dtype=torch.uint8)
            else:
                masks = torch.zeros((0, height, width), dtype=torch.uint8)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.bool)
            area = torch.as_tensor(area)

        image_id = image_annotations.iloc[0]["image_id"]

        targets = {
            "image_id": image_id,
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "iscrowd": iscrowd,
            "area": area,
        }

        return targets

    def __getitem__(self, index):
        image_id = self.image_names[index]
        image_path = os.path.join(self.root_dir, image_id)
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        targets = self.annotations_for_path(self.image_names[index], image_path)

        # Apply augmentations
        np_image = np.array(image)
        image_tensor = (
            torch.from_numpy(np_image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        )
        boxes_tensor = torch.as_tensor(targets["boxes"], dtype=torch.float32).unsqueeze(0)
        masks = targets["masks"]
        if len(masks) > 0:
            masks = np.stack(masks)
            masks = (masks > 0).astype(np.uint8)
            masks = torch.as_tensor(masks, dtype=torch.uint8).unsqueeze(0)
        else:
            masks = torch.zeros((0, height, width), dtype=torch.uint8).unsqueeze(0)

        augmented_image, augmented_boxes, augmented_masks = self.transform(
            image_tensor, boxes_tensor, masks
        )

        # Convert to tensor
        image = augmented_image.squeeze()
        boxes = augmented_boxes.squeeze()
        masks = augmented_masks.squeeze()
        labels = torch.as_tensor(targets["labels"], dtype=torch.int64)
        iscrowd = torch.as_tensor(targets["iscrowd"], dtype=torch.bool)
        area = torch.as_tensor(targets["area"])
        image_id = targets["image_id"]

        # Filter out-of-bounds boxes and sync with transformed
        # segmentation masks
        filter_w = min(image_tensor.shape[3], image.shape[2])
        filter_h = min(image_tensor.shape[2], image.shape[1])
        if boxes.dim() == 2 and boxes.shape[0] > 0:
            boxes[:, 0] = torch.clamp(boxes[:, 0], min=0, max=filter_w)
            boxes[:, 1] = torch.clamp(boxes[:, 1], min=0, max=filter_h)
            boxes[:, 2] = torch.clamp(boxes[:, 2], min=0, max=filter_w)
            boxes[:, 3] = torch.clamp(boxes[:, 3], min=0, max=filter_h)
            box_w = boxes[:, 2] - boxes[:, 0]
            box_h = boxes[:, 3] - boxes[:, 1]
            valid = (box_w >= 1) & (box_h >= 1)

            boxes = boxes[valid]
            labels = labels[valid]
            if masks.dim() == 3:
                masks = masks[valid]
            iscrowd = iscrowd[valid]
            area = area[valid]

        targets = {
            "image_id": image_id,
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "iscrowd": iscrowd,
            "area": area,
        }

        return image, targets


# ---------- ImageFolder alignment utilities ----------


class FixedClassImageFolder(ImageFolder):
    """ImageFolder that enforces a provided class_to_idx mapping.

    Samples and targets are remapped based on the folder names so that
    the numeric labels strictly follow the supplied mapping. Classes
    absent in the dataset are simply not represented in samples.
    """

    def __init__(self, root, class_to_idx, transform=None):
        # Build with super to scan files
        super().__init__(root=root, transform=transform)

        # Force mapping and classes order
        self.class_to_idx = dict(class_to_idx)
        classes = [None] * len(self.class_to_idx)
        for name, idx in self.class_to_idx.items():
            if idx < len(classes):
                classes[idx] = name
        self.classes = classes

        # Remap samples/targets by reading class name from path
        remapped_samples = []
        remapped_targets = []
        for path, _ in self.samples:
            cls_name = os.path.basename(os.path.dirname(path))
            if cls_name in self.class_to_idx:
                target = self.class_to_idx[cls_name]
                remapped_samples.append((path, target))
                remapped_targets.append(target)

        self.samples = remapped_samples
        # Torchvision aliases 'imgs' to 'samples' historically
        self.imgs = list(remapped_samples)
        self.targets = remapped_targets


def create_aligned_image_folders(
    train_root, val_root, transform_train=None, transform_val=None
):
    """Create train/val ImageFolders that share an aligned class_to_idx.

    - Computes the union of class folder names across train and val roots
    - Uses a single mapping (sorted by class name) for both datasets
    - Returns two ImageFolder instances with remapped samples/targets
    """

    def _classes_in(root):
        try:
            return sorted(
                [e.name for e in os.scandir(root) if e.is_dir()], key=lambda x: x
            )
        except FileNotFoundError:
            return []

    train_classes = set(_classes_in(train_root))
    val_classes = set(_classes_in(val_root))
    union_classes = sorted(train_classes.union(val_classes))
    class_to_idx = {name: idx for idx, name in enumerate(union_classes)}

    train_ds = FixedClassImageFolder(
        train_root, class_to_idx=class_to_idx, transform=transform_train
    )
    val_ds = FixedClassImageFolder(
        val_root, class_to_idx=class_to_idx, transform=transform_val
    )

    return train_ds, val_ds
