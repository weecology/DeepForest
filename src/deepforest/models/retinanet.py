import warnings
from pathlib import Path

import torch
import torchvision
from huggingface_hub import PyTorchModelHubMixin
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.retinanet import AnchorGenerator, RetinaNet
from torchvision.ops import misc as misc_nn_ops
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from deepforest.model import BaseModel


class RetinaNetHub(RetinaNet, PyTorchModelHubMixin):
    """RetinaNet with a ResNet-50 FPN backbone and Hugging Face Hub support.

    When creating a new detector, pass ``backbone_weights`` (for example,
    ``"COCO_V1"``) to initialize the ResNet-50 + FPN backbone from torchvision
    RetinaNet weights.

    Args:
        backbone_weights: Optional torchvision ``RetinaNet_ResNet50_FPN_Weights``
            name or enum used to initialize the backbone (e.g. ``"COCO_V1"``).
        num_classes: Number of detection classes.
        nms_thresh: IoU threshold for non-maximum suppression.
        score_thresh: Minimum score threshold for predicted boxes.
        label_dict: Mapping from class name to integer class ID.
        **kwargs: Additional keyword arguments passed to
            ``torchvision.models.detection.RetinaNet``.
    """

    task: str = "box"

    def __init__(
        self,
        backbone_weights: str | None = None,
        num_classes: int = 1,
        nms_thresh: float = 0.05,
        score_thresh: float = 0.5,
        label_dict: dict = None,
        **kwargs,
    ):
        if label_dict is not None:
            self._validate_labels(num_classes, label_dict)

        # The RetinaNet class requires us to provide a backbone model.
        if backbone_weights is not None:
            backbone = torchvision.models.detection.retinanet_resnet50_fpn(
                weights=backbone_weights,
                weights_backbone=None,
            ).backbone
        else:
            # These settings are hard-coded
            # by the design of RetinaNet-ResNet50.
            backbone = resnet_fpn_backbone(
                backbone_name="resnet50",
                weights=None,
                norm_layer=misc_nn_ops.FrozenBatchNorm2d,
                trainable_layers=3,
                returned_layers=[2, 3, 4],
                extra_blocks=LastLevelP6P7(256, 256),
            )

        super().__init__(
            backbone=backbone,
            num_classes=num_classes,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            **kwargs,
        )

        # See docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_load_state_dict_pre_hook
        # For backwards compatibility with earlier versions of torch, call the _ method
        self._register_load_state_dict_pre_hook(
            RetinaNetHub._strip_legacy_prefix, with_module=True
        )

        self.num_classes = num_classes
        self.label_dict = label_dict
        self.kwargs = kwargs

        self.update_config()

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path, *, num_classes=None, label_dict=None, **kwargs
    ):
        """This function overrides the default from_pretrained method to better
        support overriding the number of classes in a pretrained model.

        If the target num_classes differs from the model's num_classes,
        then the model heads are reinitialized to compensate.
        """
        model = super().from_pretrained(pretrained_model_name_or_path, **kwargs)

        # Override class info if specified
        if num_classes is not None and label_dict is not None:
            cls._validate_labels(num_classes, label_dict)

            if num_classes != model.num_classes:
                warnings.warn(
                    f"The number of classes in your config differs "
                    f"compared to the model checkpoint ({model.num_classes}-class)."
                    f" If you are fine-tuning on a new dataset that "
                    f"has {num_classes} then this is expected.",
                    stacklevel=2,
                )

                model._adjust_classes(num_classes)

            model.label_dict = label_dict
            model.update_config()

        return model

    @staticmethod
    def _validate_labels(num_classes: int, label_dict: dict) -> None:
        """Validate that num_classes and label_dict are consistent."""
        if len(label_dict) != num_classes:
            raise ValueError(
                f"num_classes ({num_classes}) does not match the number of labels "
                f"in label_dict ({len(label_dict)})."
            )
        if len(set(label_dict.values())) != len(label_dict):
            raise ValueError("Found duplicate label IDs in label_dict.")
        if sorted(label_dict.values()) != list(range(num_classes)):
            raise ValueError(
                f"label_dict {label_dict} has invalid IDs for num_classes={num_classes}. "
                f"Label IDs must run from 0 to {num_classes - 1}; no background class is needed."
            )

    def _adjust_classes(self, num_classes):
        self.num_classes = num_classes

        self.head.classification_head = (
            torchvision.models.detection.retinanet.RetinaNetClassificationHead(
                in_channels=self.backbone.out_channels,
                num_classes=num_classes,
                num_anchors=self.head.classification_head.num_anchors,
            )
        )
        self.head.regression_head = (
            torchvision.models.detection.retinanet.RetinaNetRegressionHead(
                in_channels=self.backbone.out_channels,
                num_anchors=self.head.classification_head.num_anchors,
            )
        )

    def update_config(self):
        # Stored as config on HF
        self._hub_mixin_config = {
            "num_classes": self.num_classes,
            "nms_thresh": self.nms_thresh,
            "score_thresh": self.score_thresh,
            "label_dict": self.label_dict,
            **self.kwargs,
        }

    @staticmethod
    def _strip_legacy_prefix(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Static method to fixup state dict keys from older DeepForest
        checkpoints. The method simply renames keys that start with "model."
        and the hook is called before from_pretrained (and load_state_dict) is
        called.

        The function signature is required by PyTorch but most of the
        arguments are undocumented and we don't use them.
        """
        if prefix:
            return

        to_add = {}
        to_delete = []
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_k = k.replace("model.", "", 1)  # -> "backbone.*"
                to_add[new_k] = v
                to_delete.append(k)

        for k in to_delete:
            del state_dict[k]
        state_dict.update(to_add)


class Model(BaseModel):
    def __init__(self, config, **kwargs):
        super().__init__(config)

    def create_anchor_generator(
        self, sizes=((8, 16, 32, 64, 128, 256, 400),), aspect_ratios=((0.5, 1.0, 2.0),)
    ):
        """
        Create anchor box generator as a function of sizes and aspect ratios
        Documented https://github.com/pytorch/vision/blob/67b25288ca202d027e8b06e17111f1bcebd2046c/torchvision/models/detection/anchor_utils.py#L9
        let's make the network generate 5 x 3 anchors per spatial
        location, with 5 different sizes and 3 different aspect
        ratios. We have a Tuple[Tuple[int]] because each feature
        map could potentially have different sizes and
        aspect ratios
        Args:
            sizes:
            aspect_ratios:

        Returns: anchor_generator, a pytorch module

        """
        anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=aspect_ratios)

        return anchor_generator

    def create_model(
        self,
        pretrained: str | Path | None = None,
        *,
        revision: str | None = None,
        map_location: str | torch.device | None = None,
        **hf_args,
    ) -> RetinaNetHub:
        """Create a retinanet model
        Args:
            pretrained (str | Path | None): If supplied, specifies repository ID for weight download, otherwise use default COCO weights
            revision (str | None): Repository revision
            map_location (str | torch.device | None): Device to load weights onto
            **hf_args: Any other arguments to load_pretrained
        Returns:
            model: a pytorch nn module
        """
        # Avoid serializing non plain data
        label_dict = dict(self.config.label_dict) if self.config.label_dict else None

        if pretrained is None:
            model = RetinaNetHub(
                backbone_weights="COCO_V1",
                num_classes=self.config.num_classes,
                nms_thresh=self.config.nms_thresh,
                score_thresh=self.config.score_thresh,
                label_dict=label_dict,
                detections_per_img=self.config.detections_per_img,
                topk_candidates=self.config.topk_candidates,
            )
        else:
            # Pre 2.0 compatibility, the score_threshold used to be stored under retinanet.score_thresh
            try:
                self.config.score_thresh = self.config.retinanet.score_thresh
            except AttributeError:
                pass

            model = RetinaNetHub.from_pretrained(
                pretrained,
                revision=revision,
                num_classes=self.config.num_classes,
                label_dict=label_dict,
                nms_thresh=self.config.nms_thresh,
                score_thresh=self.config.score_thresh,
                detections_per_img=self.config.detections_per_img,
                topk_candidates=self.config.topk_candidates,
                **hf_args,
            )

        # Freeze the ResNet; the feature pyramid and heads are still trained.
        if self.config.train.freeze_backbone:
            model.backbone.body.requires_grad_(False)

        return model.to(map_location)
