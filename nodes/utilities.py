import torch
import json

from ..utils.logging import debug_log, log


def _chunk_bounds(total_items: int, n_splits: int) -> list[tuple[int, int]]:
    """Return contiguous [start, end) bounds for n_splits chunks."""
    split_count = max(1, int(n_splits))
    total = max(0, int(total_items))
    base, remainder = divmod(total, split_count)

    bounds: list[tuple[int, int]] = []
    start = 0
    for idx in range(split_count):
        size = base + (1 if idx < remainder else 0)
        end = start + size
        bounds.append((start, end))
        start = end
    return bounds


class DistributedSeed:
    """
    Distributes seed values across multiple GPUs.
    On master: passes through the original seed.
    On workers: adds offset based on worker ID.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed": ("INT", {
                    "default": 1125899906842, 
                    "min": 0,
                    "max": 1125899906842624,
                    "forceInput": False  # Widget by default, can be converted to input
                }),
            },
            "hidden": {
                "is_worker": ("BOOLEAN", {"default": False}),
                "worker_id": ("STRING", {"default": ""}),
            },
        }
    
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)
    FUNCTION = "distribute"
    CATEGORY = "utils"
    
    def distribute(self, seed, is_worker=False, worker_id=""):
        if not is_worker:
            # Master node: pass through original values
            debug_log(f"Distributor - Master: seed={seed}")
            return (seed,)
        else:
            # Worker node: apply offset based on worker index
            # Find worker index from enabled_worker_ids
            try:
                # Worker IDs are passed as "worker_0", "worker_1", etc.
                if worker_id.startswith("worker_"):
                    worker_index = int(worker_id.split("_")[1])
                else:
                    # Fallback: try to parse as direct index
                    worker_index = int(worker_id)
                
                offset = worker_index + 1
                new_seed = seed + offset
                debug_log(f"Distributor - Worker {worker_index}: seed={seed} → {new_seed}")
                return (new_seed,)
            except (ValueError, IndexError) as e:
                debug_log(f"Distributor - Error parsing worker_id '{worker_id}': {e}")
                # Fallback: return original seed
                return (seed,)


# Define ByPassTypeTuple for flexible return types
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

any_type = AnyType("*")


class DistributedValue:
    """
    Outputs a different value per worker.
    On master: returns default_value.
    On workers: looks up the worker-specific value from a JSON map,
    falling back to default_value if not set.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "default_value": ("STRING", {"default": ""}),
                "worker_values": ("STRING", {"default": "{}"}),
            },
            "hidden": {
                "is_worker": ("BOOLEAN", {"default": False}),
                "worker_id": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("value",)
    FUNCTION = "distribute"
    CATEGORY = "utils"

    @staticmethod
    def _coerce(value, value_type):
        """Convert a string value to the requested type."""
        if value_type == "INT":
            return int(float(value))
        if value_type == "FLOAT":
            return float(value)
        return value  # STRING and COMBO stay as strings

    @staticmethod
    def _coerce_safe(value, value_type):
        """Best-effort coercion with graceful fallback to original value."""
        try:
            return DistributedValue._coerce(value, value_type)
        except (TypeError, ValueError):
            return value

    def distribute(self, default_value, worker_values="{}", is_worker=False, worker_id=""):
        values = {}
        value_type = "STRING"

        try:
            values = json.loads(worker_values) if isinstance(worker_values, str) else worker_values
            if not isinstance(values, dict):
                values = {}
        except json.JSONDecodeError as e:
            debug_log(f"DistributedValue - Error parsing worker_values: {e}")
            values = {}

        value_type = values.get("_type", "STRING")
        coerced_default = self._coerce_safe(default_value, value_type)

        if not is_worker:
            debug_log(f"DistributedValue - Master: returning default '{coerced_default}'")
            return (coerced_default,)

        try:
            if worker_id.startswith("worker_"):
                idx = int(worker_id.split("_")[1])
            else:
                idx = int(worker_id)
            key = str(idx + 1)  # worker_0 → key "1" (1-indexed)
            raw = values.get(key, "")
            if raw:
                coerced = self._coerce(raw, value_type)
                debug_log(f"DistributedValue - Worker {idx}: returning '{coerced}'")
                return (coerced,)
        except (ValueError, IndexError) as e:
            debug_log(f"DistributedValue - Error: {e}")
        debug_log(f"DistributedValue - Worker fallback: returning default '{coerced_default}'")
        return (coerced_default,)

class DistributedModelName:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"default": ""}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("output",)
    FUNCTION = "log_input"
    OUTPUT_NODE = True
    CATEGORY = "utils"

    def _stringify(self, value):
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float, bool)):
            return str(value)
        try:
            return json.dumps(value, indent=4)
        except Exception:
            return str(value)

    def _update_workflow(self, extra_pnginfo, unique_id, values):
        if not extra_pnginfo:
            return
        info = extra_pnginfo[0] if isinstance(extra_pnginfo, list) else extra_pnginfo
        if not isinstance(info, dict) or "workflow" not in info:
            return
        node_id = None
        if isinstance(unique_id, list) and unique_id:
            node_id = str(unique_id[0])
        elif unique_id is not None:
            node_id = str(unique_id)
        if not node_id:
            return
        workflow = info["workflow"]
        node = next((x for x in workflow["nodes"] if str(x.get("id")) == node_id), None)
        if node:
            node["widgets_values"] = [values]

    def log_input(self, text, unique_id=None, extra_pnginfo=None):
        values = []
        if isinstance(text, list):
            for val in text:
                values.append(self._stringify(val))
        else:
            values.append(self._stringify(text))

        # Keep widget display in workflow metadata if available.
        self._update_workflow(extra_pnginfo, unique_id, values)

        if isinstance(values, list) and len(values) == 1:
            return {"ui": {"text": values}, "result": (values[0],)}
        return {"ui": {"text": values}, "result": (values,)}

class ByPassTypeTuple(tuple):
    def __getitem__(self, index):
        if index > 0:
            index = 0
        item = super().__getitem__(index)
        if isinstance(item, str):
            return any_type
        return item

class ImageBatchDivider:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE",),
                "divide_by": ("INT", {
                    "default": 2, 
                    "min": 1, 
                    "max": 10, 
                    "step": 1,
                    "display": "number",
                    "tooltip": "Number of parts to divide the batch into"
                }),
            }
        }
    
    RETURN_TYPES = ByPassTypeTuple(("IMAGE", ))  # Flexible for variable outputs
    RETURN_NAMES = ByPassTypeTuple(tuple([f"batch_{i+1}" for i in range(10)]))
    FUNCTION = "divide_batch"
    OUTPUT_NODE = True
    CATEGORY = "image"
    
    def divide_batch(self, images, divide_by):
        total_splits = max(1, min(int(divide_by), 10))
        total_frames = images.shape[0]
        empty_tensor = images[:0]
        bounds = _chunk_bounds(total_frames, total_splits)
        outputs = [images[start:end] if end > start else empty_tensor for start, end in bounds]

        while len(outputs) < 10:
            outputs.append(empty_tensor)

        return tuple(outputs[:10])


class AudioBatchDivider:
    """Divides an audio waveform into multiple parts along the time/samples dimension."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "audio": ("AUDIO",),
                "divide_by": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 10,
                    "step": 1,
                    "display": "number",
                    "tooltip": "Number of parts to divide the audio into"
                }),
            }
        }

    RETURN_TYPES = ByPassTypeTuple(("AUDIO",))  # Flexible for variable outputs
    RETURN_NAMES = ByPassTypeTuple(tuple([f"audio_{i+1}" for i in range(10)]))
    FUNCTION = "divide_audio"
    OUTPUT_NODE = True
    CATEGORY = "audio"

    def divide_audio(self, audio, divide_by):
        import torch

        waveform = audio.get("waveform")
        sample_rate = audio.get("sample_rate", 44100)

        if waveform is None or waveform.numel() == 0:
            # Return empty audio for all outputs
            empty_audio = {"waveform": torch.zeros(1, 2, 1), "sample_rate": sample_rate}
            return tuple([empty_audio] * 10)

        total_splits = max(1, min(int(divide_by), 10))
        total_samples = int(waveform.shape[-1])
        bounds = _chunk_bounds(total_samples, total_splits)

        outputs = []
        empty_waveform = waveform[..., :0]
        for start, end in bounds:
            split_waveform = waveform[..., start:end] if end > start else empty_waveform
            outputs.append({
                "waveform": split_waveform,
                "sample_rate": sample_rate
            })

        # Pad with empty audio up to max (10) to match RETURN_TYPES length
        empty_audio = {
            "waveform": empty_waveform,
            "sample_rate": sample_rate
        }

        while len(outputs) < 10:
            outputs.append(empty_audio)

        return tuple(outputs)


class PromptBatch:
    """
    Creates a batch of prompts (up to 10).
    Fill in the prompt fields you need — all non-empty fields are collected
    in order.  Empty fields at the end are ignored.
    Outputs a JSON-encoded list that DistributedPrompt can consume.
    """

    MAX_PROMPTS = 10

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {},
            "optional": {},
        }
        for i in range(1, cls.MAX_PROMPTS + 1):
            inputs["optional"][f"prompt_{i}"] = (
                "STRING",
                {"default": "", "multiline": True},
            )
        return inputs

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompts",)
    FUNCTION = "batch"
    CATEGORY = "utils"

    def batch(self, **kwargs):
        prompts = []
        for i in range(1, self.MAX_PROMPTS + 1):
            text = kwargs.get(f"prompt_{i}", "")
            if text:
                prompts.append(text)
        if not prompts:
            prompts = [""]
        result = json.dumps(prompts)
        debug_log(f"PromptBatch - {len(prompts)} prompts: {prompts}")
        return (result,)


class DistributedPrompt:
    """
    Picks the right prompt for the current participant from a PromptBatch.

    Master  → prompts[0]  (first prompt)
    worker_0 → prompts[1]  (second prompt)
    worker_1 → prompts[2]  (third prompt)
    ...and so on.  Falls back to the last available prompt if the
    worker index exceeds the batch size.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "is_worker": ("BOOLEAN", {"default": False}),
                "worker_id": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "distribute"
    CATEGORY = "utils"

    def distribute(self, prompts, is_worker=False, worker_id=""):
        try:
            prompt_list = json.loads(prompts) if isinstance(prompts, str) else prompts
            if not isinstance(prompt_list, list) or len(prompt_list) == 0:
                prompt_list = [""]
        except json.JSONDecodeError as e:
            debug_log(f"DistributedPrompt - JSON error: {e}")
            prompt_list = [prompts] if isinstance(prompts, str) else [""]

        if not is_worker:
            chosen = prompt_list[0]
            debug_log(f"DistributedPrompt - Master: '{chosen}'")
            return (chosen,)

        try:
            if worker_id.startswith("worker_"):
                idx = int(worker_id.split("_")[1])
            else:
                idx = int(worker_id)
            # worker_0 → index 1, worker_1 → index 2, etc.
            pick = idx + 1
        except (ValueError, IndexError):
            pick = 1

        # Clamp to last available prompt if batch is smaller than worker count
        pick = min(pick, len(prompt_list) - 1)
        chosen = prompt_list[pick]
        debug_log(f"DistributedPrompt - Worker {worker_id}: '{chosen}'")
        return (chosen,)


class ImageBatch:
    """
    Collects up to 10 input images into a single batched tensor.
    Connect only the images you need — unused inputs are ignored.
    Outputs an IMAGE tensor with shape [N, H, W, C] where N is the
    number of connected inputs.  Pair with DistributedImage to assign
    one image per dispatch.
    """

    MAX_IMAGES = 10

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {"required": {}, "optional": {}}
        for i in range(1, cls.MAX_IMAGES + 1):
            inputs["optional"][f"image_{i}"] = ("IMAGE",)
        return inputs

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "batch"
    CATEGORY = "image"

    def batch(self, **kwargs):
        tensors = []
        for i in range(1, self.MAX_IMAGES + 1):
            img = kwargs.get(f"image_{i}")
            if img is not None and img.numel() > 0:
                tensors.append(img if img.dim() == 4 else img.unsqueeze(0))
        if not tensors:
            debug_log("ImageBatch - no images provided, returning empty tensor")
            return (torch.zeros(0, 64, 64, 3, dtype=torch.float32),)
        combined = torch.cat(tensors, dim=0)
        debug_log(f"ImageBatch - combined {len(tensors)} inputs → shape {list(combined.shape)}")
        return (combined,)


class DistributedImage:
    """
    Picks the right image for the current dispatch from an ImageBatch.

    Uses the same hidden prompt_index as DistributedPrompt so that
    prompt N and image N are always paired together.
    Falls back to the last available image when the index exceeds
    the batch size.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "hidden": {
                "is_worker": ("BOOLEAN", {"default": False}),
                "worker_id": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "distribute"
    CATEGORY = "image"

    def distribute(self, images, is_worker=False, worker_id=""):
        total = images.shape[0]
        if total == 0:
            debug_log("DistributedImage - empty batch, passing through")
            return (images,)

        if not is_worker:
            chosen = images[0:1]
            debug_log(f"DistributedImage - Master: image 0 of {total}")
            return (chosen,)

        try:
            if worker_id.startswith("worker_"):
                idx = int(worker_id.split("_")[1])
            else:
                idx = int(worker_id)
            pick = idx + 1
        except (ValueError, IndexError):
            pick = 1

        pick = min(pick, total - 1)
        chosen = images[pick : pick + 1]
        debug_log(f"DistributedImage - Worker {worker_id}: image {pick} of {total}")
        return (chosen,)


class DistributedEmptyImage:
    """Produces an empty IMAGE batch used when the master delegates all work."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "height": ("INT", {"default": 64, "min": 1, "max": 4096, "step": 1}),
                "width": ("INT", {"default": 64, "min": 1, "max": 4096, "step": 1}),
                "channels": ("INT", {"default": 3, "min": 1, "max": 4, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "create"
    CATEGORY = "image"

    def create(self, height, width, channels):
        import torch

        shape = (0, height, width, channels)
        tensor = torch.zeros(shape, dtype=torch.float32)
        return (tensor,)
