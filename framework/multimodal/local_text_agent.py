import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
)



DEFAULT_BASE_MODEL = "models/base"
DEFAULT_THERAPIST_LORA = "models/therapist"
DEFAULT_STRATEGY_LORA = "models/strategy"
DEFAULT_TOOL_LORA = "models/tool"
DEFAULT_HOMEWORK_LORA = "models/homework"
DEFAULT_VL_THERAPIST_BASE_MODEL = "models/vision/"
DEFAULT_VL_THERAPIST_LORA = "models/therapist_vl"


@dataclass
class AgentSpec:
    model_path: str
    lora_path: str = ""
    device: str = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    system_prompt: str = ""


@dataclass
class VLTherapistSpec:
    model_path: str
    lora_path: str = ""
    device: str = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    system_prompt: str = ""
    enabled: bool = True


def _pick_device(device_pref: str) -> str:
    pref = (device_pref or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    if pref.startswith("cuda"):
        return pref if torch.cuda.is_available() else "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _build_dtype(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _load_vl_model(model_path: str, device: str):
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=_build_dtype(device),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=None,
        )
    except Exception:
        pass

    from transformers import Qwen2VLForConditionalGeneration

    return Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=_build_dtype(device),
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map=None,
    )


class LocalTextAgentRouter:
    def __init__(
        self,
        therapist: AgentSpec,
        strategy: AgentSpec,
        tool: AgentSpec,
        homework: AgentSpec,
        vl_therapist: Optional[VLTherapistSpec] = None,
    ):
        self.specs: Dict[str, AgentSpec] = {
            "therapist": therapist,
            "strategy": strategy,
            "tool": tool,
            "homework": homework,
        }
        base_model_path = therapist.model_path
        for name, spec in self.specs.items():
            if spec.model_path != base_model_path:
                raise ValueError(
                    f"All text local agents must share the same base model. "
                    f"{name} uses {spec.model_path}, expected {base_model_path}."
                )

        self.device = _pick_device(therapist.device)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=_build_dtype(self.device),
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=None,
            use_cache=True,
        )
        self.base_model_path = base_model_path
        self.adapter_names: Dict[str, str] = {}

        first_adapter_name = None
        current_model = base_model
        for agent_name, spec in self.specs.items():
            lora_path = (spec.lora_path or "").strip()
            if not lora_path:
                raise ValueError(f"Missing lora_path for local agent '{agent_name}'")
            adapter_name = agent_name
            if first_adapter_name is None:
                current_model = PeftModel.from_pretrained(
                    base_model,
                    lora_path,
                    adapter_name=adapter_name,
                )
                first_adapter_name = adapter_name
            else:
                current_model.load_adapter(lora_path, adapter_name=adapter_name)
            self.adapter_names[agent_name] = adapter_name

        self.model = current_model.to(self.device).eval()
        self.model.set_adapter(first_adapter_name)

        self.vl_spec = vl_therapist
        self.vl_device = None
        self.vl_processor = None
        self.vl_model = None
        if vl_therapist and vl_therapist.enabled:
            self._init_vl_therapist(vl_therapist)

    def _init_vl_therapist(self, spec: VLTherapistSpec) -> None:
        self.vl_device = _pick_device(spec.device)
        self.vl_processor = AutoProcessor.from_pretrained(
            spec.model_path,
            trust_remote_code=True,
        )
        base_model = _load_vl_model(spec.model_path, self.vl_device)
        lora_path = (spec.lora_path or "").strip()
        if lora_path:
            self.vl_model = PeftModel.from_pretrained(base_model, lora_path)
        else:
            self.vl_model = base_model
        self.vl_model = self.vl_model.to(self.vl_device).eval()

    def _generate_one(self, spec: AgentSpec, prompt: str) -> str:
        messages = []
        if spec.system_prompt:
            messages.append({"role": "system", "content": spec.system_prompt})
        messages.append({"role": "user", "content": prompt})

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generate_kwargs = {
            "max_new_tokens": int(spec.max_new_tokens),
            "do_sample": bool(spec.do_sample),
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if bool(spec.do_sample):
            generate_kwargs["temperature"] = float(spec.temperature)
            generate_kwargs["top_p"] = float(spec.top_p)

        with torch.no_grad():
            generated = self.model.generate(**model_inputs, **generate_kwargs)

        out_ids = generated[:, model_inputs.input_ids.shape[1] :]
        out_text = self.tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0]
        return (out_text or "").strip()

    def _generate_therapist_vl(self, prompt: str, image_path: str = "") -> str:
        from qwen_vl_utils import process_vision_info

        if self.vl_model is None or self.vl_processor is None or self.vl_spec is None:
            return self._generate_one(self.specs["therapist"], prompt)

        content = []
        image_path = str(image_path or "").strip()
        if image_path:
            content.append({"type": "image", "image": image_path})
        content.append({"type": "text", "text": prompt})

        messages = []
        if self.vl_spec.system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self.vl_spec.system_prompt}],
                }
            )
        messages.append({"role": "user", "content": content})

        text = self.vl_processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        proc_kwargs = {
            "text": [text],
            "padding": True,
            "return_tensors": "pt",
        }
        if image_inputs:
            proc_kwargs["images"] = image_inputs
        if video_inputs:
            proc_kwargs["videos"] = video_inputs
        inputs = self.vl_processor(**proc_kwargs)
        inputs = {k: v.to(self.vl_model.device) for k, v in inputs.items()}

        generate_kwargs = {
            "max_new_tokens": int(self.vl_spec.max_new_tokens),
            "do_sample": bool(self.vl_spec.do_sample),
        }
        if bool(self.vl_spec.do_sample):
            generate_kwargs["temperature"] = float(self.vl_spec.temperature)
            generate_kwargs["top_p"] = float(self.vl_spec.top_p)

        with torch.no_grad():
            generated = self.vl_model.generate(**inputs, **generate_kwargs)

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated)
        ]
        output_text = self.vl_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return (output_text[0] or "").strip()

    def call(self, agent_name: str, prompt: str, image_path: str = "") -> str:
        key = (agent_name or "").strip().lower()
        if key not in self.specs:
            raise ValueError(f"unsupported local agent: {agent_name}")
        if key == "therapist":
            return self._generate_therapist_vl(prompt=prompt, image_path=image_path)
        self.model.set_adapter(self.adapter_names[key])
        return self._generate_one(self.specs[key], prompt)

    def call_therapist(self, prompt: str, image_path: str = "") -> str:
        return self.call("therapist", prompt, image_path=image_path)

    def call_strategy(self, prompt: str) -> str:
        return self.call("strategy", prompt)

    def call_tool(self, prompt: str) -> str:
        return self.call("tool", prompt)

    def call_homework(self, prompt: str) -> str:
        return self.call("homework", prompt)


def _default_router_from_env() -> LocalTextAgentRouter:
    base_model = os.getenv("LOCAL_AGENT_BASE_MODEL", DEFAULT_BASE_MODEL)
    device = os.getenv("LOCAL_AGENT_DEVICE", "auto")
    therapist_max_new_tokens = int(os.getenv("LOCAL_THERAPIST_MAX_NEW_TOKENS", "512"))
    therapist_temperature = float(os.getenv("LOCAL_THERAPIST_TEMPERATURE", "0.7"))
    therapist_top_p = float(os.getenv("LOCAL_THERAPIST_TOP_P", "0.9"))
    therapist_do_sample = os.getenv("LOCAL_THERAPIST_DO_SAMPLE", "true").lower() == "true"
    vl_enabled = os.getenv("LOCAL_VL_THERAPIST_ENABLED", "true").lower() == "true"
    vl_base = os.getenv("LOCAL_VL_THERAPIST_BASE_MODEL", DEFAULT_VL_THERAPIST_BASE_MODEL)
    vl_lora = os.getenv("LOCAL_VL_THERAPIST_LORA", DEFAULT_VL_THERAPIST_LORA)
    vl_device = os.getenv("LOCAL_VL_THERAPIST_DEVICE", device)
    return LocalTextAgentRouter(
        therapist=AgentSpec(
            model_path=base_model,
            lora_path=os.getenv("LOCAL_THERAPIST_LORA", DEFAULT_THERAPIST_LORA),
            device=device,
            max_new_tokens=therapist_max_new_tokens,
            temperature=therapist_temperature,
            top_p=therapist_top_p,
            do_sample=therapist_do_sample,
        ),
        strategy=AgentSpec(
            model_path=base_model,
            lora_path=os.getenv("LOCAL_STRATEGY_LORA", DEFAULT_STRATEGY_LORA),
            device=device,
            max_new_tokens=int(os.getenv("LOCAL_STRATEGY_MAX_NEW_TOKENS", "512")),
            temperature=float(os.getenv("LOCAL_STRATEGY_TEMPERATURE", "0.7")),
            top_p=float(os.getenv("LOCAL_STRATEGY_TOP_P", "0.9")),
            do_sample=os.getenv("LOCAL_STRATEGY_DO_SAMPLE", "false").lower() == "true",
        ),
        tool=AgentSpec(
            model_path=base_model,
            lora_path=os.getenv("LOCAL_TOOL_LORA", DEFAULT_TOOL_LORA),
            device=device,
            max_new_tokens=int(os.getenv("LOCAL_TOOL_MAX_NEW_TOKENS", "512")),
            temperature=float(os.getenv("LOCAL_TOOL_TEMPERATURE", "0.7")),
            top_p=float(os.getenv("LOCAL_TOOL_TOP_P", "0.9")),
            do_sample=os.getenv("LOCAL_TOOL_DO_SAMPLE", "false").lower() == "true",
        ),
        homework=AgentSpec(
            model_path=base_model,
            lora_path=os.getenv("LOCAL_HOMEWORK_LORA", DEFAULT_HOMEWORK_LORA),
            device=device,
            max_new_tokens=int(os.getenv("LOCAL_HOMEWORK_MAX_NEW_TOKENS", "256")),
            temperature=float(os.getenv("LOCAL_HOMEWORK_TEMPERATURE", "0.7")),
            top_p=float(os.getenv("LOCAL_HOMEWORK_TOP_P", "0.9")),
            do_sample=os.getenv("LOCAL_HOMEWORK_DO_SAMPLE", "false").lower() == "true",
        ),
        vl_therapist=VLTherapistSpec(
            model_path=vl_base,
            lora_path=vl_lora,
            device=vl_device,
            max_new_tokens=therapist_max_new_tokens,
            temperature=therapist_temperature,
            top_p=therapist_top_p,
            do_sample=therapist_do_sample,
            enabled=vl_enabled,
        ),
    )


_ROUTER: Optional[LocalTextAgentRouter] = None


def init_local_text_agent(router: Optional[LocalTextAgentRouter] = None) -> LocalTextAgentRouter:
    global _ROUTER
    _ROUTER = router or _default_router_from_env()
    return _ROUTER


def get_local_text_agent() -> LocalTextAgentRouter:
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = _default_router_from_env()
    return _ROUTER


def call_therapist_local(prompt: str, image_path: str = "") -> str:
    return get_local_text_agent().call_therapist(prompt, image_path=image_path)


def call_strategy_local(prompt: str) -> str:
    return get_local_text_agent().call_strategy(prompt)


def call_tool_local(prompt: str) -> str:
    return get_local_text_agent().call_tool(prompt)


def call_homework_local(prompt: str) -> str:
    return get_local_text_agent().call_homework(prompt)


def call_local(agent_name: str, prompt: str, image_path: str = "") -> str:
    return get_local_text_agent().call(agent_name, prompt, image_path=image_path)
