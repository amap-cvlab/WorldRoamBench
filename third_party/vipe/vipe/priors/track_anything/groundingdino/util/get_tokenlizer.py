import os

from transformers import AutoTokenizer, BertModel, RobertaModel

from vipe.utils.cache_paths import get_hf_model_snapshot_dir

# 本地模型路径映射，优先使用本地路径，避免联网下载
LOCAL_MODEL_PATH_MAP = {
    "bert-base-uncased": "bert-base-uncased",
    "roberta-base": "roberta-base",
}


def _resolve_model_path(text_encoder_type: str) -> str:
    """优先使用本地缓存路径，若本地不存在则回退到原始名称（联网下载）。"""
    local_repo_name = LOCAL_MODEL_PATH_MAP.get(text_encoder_type)
    if local_repo_name:
        local_path = get_hf_model_snapshot_dir(local_repo_name)
        if local_path and local_path.is_dir():
            return str(local_path)
    return text_encoder_type


def get_tokenlizer(text_encoder_type):
    if not isinstance(text_encoder_type, str):
        if hasattr(text_encoder_type, "text_encoder_type"):
            text_encoder_type = text_encoder_type.text_encoder_type
        elif text_encoder_type.get("text_encoder_type", False):
            text_encoder_type = text_encoder_type.get("text_encoder_type")
        elif os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type):
            pass
        else:
            raise ValueError(
                "Unknown type of text_encoder_type: {}".format(type(text_encoder_type))
            )

    tokenizer = AutoTokenizer.from_pretrained(_resolve_model_path(text_encoder_type))
    return tokenizer

def get_pretrained_language_model(text_encoder_type):
    resolved_path = _resolve_model_path(text_encoder_type)
    if text_encoder_type == "bert-base-uncased" or (
        os.path.isdir(text_encoder_type) and os.path.exists(text_encoder_type)
    ):
        return BertModel.from_pretrained(resolved_path)
    if text_encoder_type == "roberta-base":
        return RobertaModel.from_pretrained(resolved_path)

    raise ValueError("Unknown text_encoder_type {}".format(text_encoder_type))