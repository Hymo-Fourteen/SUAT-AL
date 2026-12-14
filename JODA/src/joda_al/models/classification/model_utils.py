import os
import torch
from contextlib import nullcontext
from typing import Dict, Any, Optional

from joda_al.models import custom_models as resnet, torchResnet
from joda_al.models import dinov3 as dino_backbones
from joda_al.models.model_lib import EnsembleModel
from joda_al.models.query_models.query_models import GenericLossNet
from joda_al.utils.method_utils import is_loss_learning, is_method_of
import copy


def device_context(device):
    """Return a CUDA device context or a no-op context for CPU."""
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def setup_classification_model(
    method: str,
    device: Any,
    dataset_config: Dict,
    training_config: Dict,
    cls_counts: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Set up classification model(s) and any required modules for a given method and configuration.

    Args:
        method (str): The active learning method.
        device (Any): The CUDA device.
        dataset_config (Dict): Dataset configuration.
        training_config (Dict): Training configuration.
        cls_counts (Optional[Any]): Optional class counts.

    Returns:
        Dict[str, Any]: Dictionary containing the task model and any additional modules.
    """
    with device_context(device):
        if training_config.get("ensemble", False) is True:
            task_model = classification_ensemble_factory(dataset_config, method, training_config, device)
        else:
            task_model = classification_model_factory(dataset_config, method, training_config, device)

        models = {"task": task_model}
        if is_loss_learning(method):
            feature_sizes = dataset_config["feature_sizes"][training_config["model"]]
            loss_module = GenericLossNet(feature_sizes, task_model.num_channels).to(device)
            models['module'] = loss_module
        elif is_method_of(method, ["LfOSA"]):
            detector_dataset_config = copy.deepcopy(dataset_config)
            detector_dataset_config["num_classes"] = dataset_config["num_classes"] + 1
            detector = classification_model_factory(detector_dataset_config, method, training_config, device)
            models["module"] = detector
        if training_config["load_from_checkpoint"] != "":
            models = load_pretrained_checkpoint(models, training_config)
        return models


def load_pretrained_checkpoint(
    models: Dict[str, Any],
    config: Dict
) -> Dict[str, Any]:
    """
    Load pretrained weights into the task model from a checkpoint.

    Args:
        models (Dict[str, Any]): Dictionary containing the task model.
        config (Dict): Training configuration containing checkpoint path.

    Returns:
        Dict[str, Any]: Updated models with loaded weights.
    """
    model_name = config["load_from_checkpoint"]
    checkpoint_loaded = torch.load(os.path.join(model_name), weights_only=False)
    checkpoint = {k.split("backbone.")[-1]: v for k, v in checkpoint_loaded.items()}
    models["task"].load_state_dict(checkpoint, strict=False)
    return models


def classification_ensemble_factory(
    dataset_config: Dict,
    method: str,
    training_config: Dict,
    device: Any,
) -> EnsembleModel:
    """
    Create an ensemble of classification models.

    Args:
        dataset_config (Dict): Dataset configuration.
        method (str): The active learning method.
        training_config (Dict): Training configuration.

    Returns:
        EnsembleModel: An ensemble of models.
    """
    models = []
    dataset_config_copy = copy.deepcopy(dataset_config)
    if method in ["aol"]:
        dataset_config_copy["num_classes"] = dataset_config["num_classes"] + 1
    for _ in range(training_config["ensemble_size"]):
        task_model = classification_model_factory(dataset_config_copy, method, training_config, device)
        models.append(task_model)
    return EnsembleModel(models)


def classification_model_factory(
    dataset_config: Dict,
    method: str,
    training_config: Dict,
    device: Any,
) -> Any:
    """
    Factory for creating a classification model based on configuration.

    Args:
        dataset_config (Dict): Dataset configuration.
        method (str): The active learning method.
        training_config (Dict): Training configuration.
        cls_head (Optional[Any]): Optional classification head.

    Returns:
        Any: Instantiated model.
    """

    #Make sure that the moodel has
    if training_config["loss_func"] == "GorLoss":
        norm_layer_type = "gn"
    else:
        norm_layer_type = "bn"

    if training_config["model"] == "Resnet18":
        task_model = resnet.ResNet18(num_classes=dataset_config["num_classes"],norm_layer_type=norm_layer_type,**training_config["model_configuration"])
    elif training_config["model"] == "Resnet18T":
        # torchvision-style ResNet18; honors the pretrained flag and uses
        # an ImageNet-pretrained backbone with a trainable classification head.
        task_model = torchResnet.ResNet18(
            num_classes=dataset_config["num_classes"],
            pretrained=training_config["pretrained"],
            progress=True,
        )
    elif training_config["model"] == "Resnet18F":
        # 与 Resnet18T 同为 torchvision 风格 backbone（stride-2 stem + maxpool，
        # 支持 256x256 输入），但**头部输入不同**：
        #   Resnet18T -> backbone.fc 的 1000 维 ImageNet logits
        #   Resnet18F -> avgpool 后的 512 维特征（only_features=True）
        # 在 RxRx1（荧光显微图，域与 ImageNet 差距极大）上实测：两者的冻结特征
        # 都能线性分开小样本，但 Resnet18F 的收敛显著更好，见
        # doc/rxrx1_random_action_log.md 的诊断章节。
        # 注意：ResNet18F 的签名不接受 norm_layer_type / model_configuration，
        # 因此这里不转发这两个参数。
        task_model = torchResnet.ResNet18F(
            num_classes=dataset_config["num_classes"],
            pretrained=training_config["pretrained"],
            progress=True,
        )
    elif training_config["model"] == "Resnet18FL":
        # torchvision 风格 backbone + **单层线性头**（头接 512d avgpool 特征）。
        # 见 torchResnet.ResNet18FL 的 docstring 与
        # doc/rxrx1_random_action_log.md：RxRx1 少样本场景下，
        # ClassificationHead 的 3 层 MLP + dropout(0.3) 过强导致无法过拟合，
        # 换单层线性头后可正常收敛。
        task_model = torchResnet.ResNet18FL(
            num_classes=dataset_config["num_classes"],
            pretrained=training_config["pretrained"],
            progress=True,
        )
    elif training_config["model"] == "Resnet50FL":
        # 与 Resnet18FL 完全对称，只把 backbone 换成 ResNet50(Bottleneck[3,4,6,3])，
        # 头接 2048d avgpool 特征。WILDS 的 RxRx1 基准用 ResNet50，
        # 此变体用于把结果对齐到文献口径（本地此前用 Resnet18FL）。
        task_model = torchResnet.ResNet50FL(
            num_classes=dataset_config["num_classes"],
            pretrained=training_config["pretrained"],
            progress=True,
        )
    elif training_config["model"] in dino_backbones.DINOV3_VARIANTS:
        # DINOv3 (ViT/16) + 单层线性头。
        #
        # 冻结开关的来源优先级：
        #   1. model_configuration.freeze_backbone（写进 run 配置，最明确）
        #   2. training_config.freeze_backbone
        #   3. 默认 True —— JODA 的 AL 每轮从零重训 200 epoch，
        #      ViT 全量微调在该预算下不可行（单 seed 9 轮需数周）。
        #      阶段一 baseline 用“冻结特征 + 线性头”的线性探针形态。
        model_cfg = training_config.get("model_configuration", {}) or {}
        freeze = model_cfg.get("freeze_backbone",
                              training_config.get("freeze_backbone", True))
        task_model = getattr(dino_backbones, training_config["model"])(
            num_classes=dataset_config["num_classes"],
            pretrained=training_config["pretrained"],
            freeze_backbone=bool(freeze),
            progress=True,
        )
    elif training_config["model"] == "Resnet18Cls":
        task_model = resnet.ResNet18Cls(num_classes=dataset_config["num_classes"],norm_layer_type=norm_layer_type,**training_config["model_configuration"])
    elif training_config["model"] == "Resnet34":
        task_model = resnet.ResNet34(num_classes=dataset_config["num_classes"],norm_layer_type=norm_layer_type,**training_config["model_configuration"])
    elif training_config["model"] == "Resnet50":
        task_model = resnet.ResNet50(num_classes=dataset_config["num_classes"],norm_layer_type=norm_layer_type,**training_config["model_configuration"])
    else:
        raise NotImplementedError(f"model {training_config['model']} not implemented")
    return task_model.to(device)
