import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_BASE_MODEL = "models/base"
DEFAULT_THERAPIST_LORA = "models/therapist"
DEFAULT_STRATEGY_LORA = "models/strategy"
DEFAULT_TOOL_LORA = "models/tool"
DEFAULT_HOMEWORK_LORA = "models/homework"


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


class LocalTextAgentRouter:
    def __init__(
        self,
        therapist: AgentSpec,
        strategy: AgentSpec,
        tool: AgentSpec,
        homework: AgentSpec,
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
                    f"All local agents must share the same base model. "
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

    def call(self, agent_name: str, prompt: str) -> str:
        key = (agent_name or "").strip().lower()
        if key not in self.specs:
            raise ValueError(f"unsupported local agent: {agent_name}")
        self.model.set_adapter(self.adapter_names[key])
        return self._generate_one(self.specs[key], prompt)

    def call_therapist(self, prompt: str) -> str:
        return self.call("therapist", prompt)

    def call_strategy(self, prompt: str) -> str:
        return self.call("strategy", prompt)

    def call_tool(self, prompt: str) -> str:
        return self.call("tool", prompt)

    def call_homework(self, prompt: str) -> str:
        return self.call("homework", prompt)


def _default_router_from_env() -> LocalTextAgentRouter:
    base_model = os.getenv("LOCAL_AGENT_BASE_MODEL", DEFAULT_BASE_MODEL)
    device = os.getenv("LOCAL_AGENT_DEVICE", "auto")
    return LocalTextAgentRouter(
        therapist=AgentSpec(
            model_path=base_model,
            lora_path=os.getenv("LOCAL_THERAPIST_LORA", DEFAULT_THERAPIST_LORA),
            device=device,
            max_new_tokens=int(os.getenv("LOCAL_THERAPIST_MAX_NEW_TOKENS", "512")),
            temperature=float(os.getenv("LOCAL_THERAPIST_TEMPERATURE", "0.7")),
            top_p=float(os.getenv("LOCAL_THERAPIST_TOP_P", "0.9")),
            do_sample=os.getenv("LOCAL_THERAPIST_DO_SAMPLE", "true").lower() == "true",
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


def call_therapist_local(prompt: str) -> str:
    return get_local_text_agent().call_therapist(prompt)


def call_strategy_local(prompt: str) -> str:
    return get_local_text_agent().call_strategy(prompt)


def call_tool_local(prompt: str) -> str:
    return get_local_text_agent().call_tool(prompt)


def call_homework_local(prompt: str) -> str:
    return get_local_text_agent().call_homework(prompt)


def call_local(agent_name: str, prompt: str) -> str:
    return get_local_text_agent().call(agent_name, prompt)
