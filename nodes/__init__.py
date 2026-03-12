from .utilities import (
    DistributedSeed,
    DistributedModelName,
    DistributedValue,
    PromptBatch,
    DistributedPrompt,
    ImageBatch,
    DistributedImage,
    ImageBatchDivider,
    AudioBatchDivider,
    DistributedEmptyImage,
    AnyType,
    ByPassTypeTuple,
    any_type,
)
from .collector import DistributedCollectorNode

NODE_CLASS_MAPPINGS = {
    "DistributedCollector": DistributedCollectorNode,
    "DistributedSeed": DistributedSeed,
    "DistributedModelName": DistributedModelName,
    "DistributedValue": DistributedValue,
    "PromptBatch": PromptBatch,
    "DistributedPrompt": DistributedPrompt,
    "ImageBatch": ImageBatch,
    "DistributedImage": DistributedImage,
    "ImageBatchDivider": ImageBatchDivider,
    "AudioBatchDivider": AudioBatchDivider,
    "DistributedEmptyImage": DistributedEmptyImage,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DistributedCollector": "Distributed Collector",
    "DistributedSeed": "Distributed Seed",
    "DistributedModelName": "Distributed Model Name",
    "DistributedValue": "Distributed Value",
    "PromptBatch": "Prompt Batch",
    "DistributedPrompt": "Distributed Prompt",
    "ImageBatch": "Image Batch",
    "DistributedImage": "Distributed Image",
    "ImageBatchDivider": "Image Batch Divider",
    "AudioBatchDivider": "Audio Batch Divider",
    "DistributedEmptyImage": "Distributed Empty Image",
}
