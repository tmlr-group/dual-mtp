"""Model loading and shared autoregressive/speculative decoding."""

import hashlib
import logging
import os
import re
import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
import transformers
from transformers import DynamicCache

from dualmtp.evaluation_runtime import default_device, synchronize
from dualmtp.models.model import set_seed
from dualmtp.models.modules import DualMTPHead


class GenerationModel:
    """
    Shared model loading and NTP/MTP generation for task-specific prompts.

    Automatic attention selection tries SDPA, FlashAttention, then eager.
    """
    
    budget_unit = "generated_tokens"
    max_new_tokens = 2048
    default_early_stop_patterns = ()

    def __init__(
        self,
        model_name_or_path: str,
        head_path: Optional[str] = None,
        head_config: Optional[Dict] = None,
        lora_path: Optional[str] = None,
        device: str = "auto",
        dtype: torch.dtype = torch.bfloat16,
        attention_backend: str = "auto",
        residual_lmhead: bool = False,
        early_stop_patterns: Optional[list] = None,
    ):
        r"""
        Initialize the model.

        Args:
            model_name_or_path: HuggingFace model path or local path
            head_path: Optional path to MTP head weights
            head_config: Configuration for MTP heads
            lora_path: Optional path to LoRA adapter
            device: Device to load model on
            dtype: Model data type
            attention_backend: auto, sdpa, flash_attention_2, or eager
            early_stop_patterns: List of regex patterns for early stopping.
                Defaults are defined by the task subclass.
                Pass empty list [] to disable early stopping.
        """
        self.device = device if device != "auto" else default_device()
        self.dtype = dtype
        self.attention_backend = attention_backend
        self.head_path = head_path
        self.head_config = head_config
        self.mode = "MTP" if head_path else "NTP"
        self.residual_lmhead = residual_lmhead
        if early_stop_patterns is None:
            self.early_stop_patterns = list(self.default_early_stop_patterns)
        else:
            self.early_stop_patterns = early_stop_patterns

        self._load_model(model_name_or_path)
        self._load_tokenizer(model_name_or_path)

        # Resize embeddings if tokenizer added new tokens (e.g. pad_token for Llama)
        if len(self.tokenizer) > self.base_model.get_input_embeddings().weight.shape[0]:
            self.base_model.resize_token_embeddings(len(self.tokenizer))

        # Load LoRA if provided
        if lora_path:
            from peft import PeftModel
            logging.info(f"Loading LoRA from {lora_path}")
            self.base_model = PeftModel.from_pretrained(self.base_model, lora_path)
            self.base_model = self.base_model.merge_and_unload()
            logging.info("LoRA merged into base model")

        if head_path:
            self._load_heads(head_path, head_config)
        else:
            self.dualmtp_heads = None
            
    def _load_model(self, model_name_or_path: str):
        """Load the base model and record the selected attention backend."""
        config = transformers.AutoConfig.from_pretrained(model_name_or_path)
        
        if self.attention_backend == "auto":
            attn_candidates = ["sdpa", "flash_attention_2", "eager"]
        else:
            attn_candidates = [self.attention_backend]
        
        for attn_impl in attn_candidates:
            try:
                device_map = self.device
                self.base_model = transformers.AutoModelForCausalLM.from_pretrained(
                    model_name_or_path,
                    config=config,
                    torch_dtype=self.dtype,
                    device_map=device_map,
                    attn_implementation=attn_impl,
                    trust_remote_code=True,
                )
                self.attention_backend = attn_impl
                logging.info(f"Model loaded with {attn_impl} attention")
                break
            except Exception as e:
                logging.warning(f"Failed to load with {attn_impl}: {e}")
        else:
            raise RuntimeError("Failed to load model with any attention implementation")
        
        self.base_model.eval()
        
    def _load_tokenizer(self, model_name_or_path: str):
        """Load tokenizer."""
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name_or_path,
            use_fast=True,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None or self.tokenizer.pad_token == self.tokenizer.eos_token:
            self.tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
        
    def _load_heads(self, head_path: str, head_config: Optional[Dict] = None):
        """Load MTP heads from checkpoint."""
        head_config = head_config or {}

        # Determine number of heads from checkpoint
        if head_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(head_path, device=str(self.device))
        elif head_path.endswith(".pt"):
            state_dict = torch.load(head_path, map_location=self.device, weights_only=False)
        elif os.path.isdir(head_path):
            # Try to load from directory
            pt_path = os.path.join(head_path, "dualmtp_lm_head.pt")
            safetensor_path = os.path.join(head_path, "dualmtp_lm_head.safetensors")
            bin_path = os.path.join(head_path, "pytorch_model.bin")
            
            if os.path.exists(pt_path):
                state_dict = torch.load(pt_path, map_location=self.device, weights_only=False)
            elif os.path.exists(safetensor_path):
                from safetensors.torch import load_file
                state_dict = load_file(safetensor_path, device=str(self.device))
            elif os.path.exists(bin_path):
                state_dict = torch.load(bin_path, map_location=self.device, weights_only=False)
                # Filter for dualmtp_heads
                head_state_dict = {}
                for k, v in state_dict.items():
                    if "dualmtp_heads" in k:
                        head_state_dict[k.replace("dualmtp_heads.", "")] = v
                state_dict = head_state_dict
            else:
                raise FileNotFoundError(f"No valid head checkpoint found in {head_path}")
        else:
            state_dict = torch.load(head_path, map_location=self.device, weights_only=False)
        
        # Count number of heads
        num_heads = max(int(k.split('.')[0]) for k in state_dict.keys()) + 1
        logging.info(f"Detected {num_heads} MTP heads in checkpoint")
        
        # Create heads
        in_features = self.base_model.lm_head.in_features
        out_features = self.base_model.lm_head.out_features
        
        self.dualmtp_heads = torch.nn.ModuleList([
            DualMTPHead(
                in_features, 
                out_features,
                rank=head_config.get("rank", 512),
            ).to(self.device).to(self.dtype)
            for _ in range(num_heads)
        ])
        
        # Load weights
        self.dualmtp_heads.load_state_dict(state_dict)
        logging.info(f"Loaded MTP heads from {head_path}")
    
    def _head_logits(self, head, hidden_states):
        """Compute head logits, optionally adding lm_head output (residual mode)."""
        logits = head(hidden_states)
        if self.residual_lmhead:
            logits = logits + self.base_model.lm_head(hidden_states)
        return logits
        
    def prepare_prompt(self, question: str) -> str:
        """Apply the chat template to the task prompt."""
        messages = [{"role": "user", "content": question}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @staticmethod
    def _ensure_dynamic_cache(past_key_values):
        """Convert tuple past_key_values to DynamicCache if needed."""
        if isinstance(past_key_values, DynamicCache):
            return past_key_values
        if isinstance(past_key_values, tuple):
            cache = DynamicCache()
            for layer_idx, layer_past in enumerate(past_key_values):
                cache.update(layer_past[0], layer_past[1], layer_idx)
            return cache
        return past_key_values

    def _should_stop_generation(self, token_ids, max_gen_len, *, block_finished=False, interval=20):
        """Apply the token budget immediately and EOS/pattern checks at block ends."""
        if len(token_ids) >= max_gen_len:
            return True
        if not block_finished:
            return False
        if token_ids[-1] == self.tokenizer.eos_token_id:
            return True
        if self.early_stop_patterns and len(token_ids) > 50 and len(token_ids) % interval == 0:
            partial = self.tokenizer.decode(token_ids[-80:], skip_special_tokens=True)
            return any(re.search(pattern, partial) for pattern in self.early_stop_patterns)
        return False

    def _record_prompt(self, text, input_ids):
        self._recorded_prompt = text
        self._recorded_prompt_ids = input_ids[0].tolist()

    def _generation_record(self, generated_ids):
        """Observe the original IDs and RNG states without sampling or retokenizing."""
        def digest(state):
            return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()

        states = {"torch_cpu": digest(torch.get_rng_state())}
        if str(self.device).startswith("cuda"):
            states["cuda"] = digest(torch.cuda.get_rng_state(self.device))
        elif str(self.device).startswith("npu"):
            states["npu"] = digest(torch.npu.get_rng_state(self.device))
        return {"token_ids": list(generated_ids),
                "prompt": self._recorded_prompt,
                "prompt_token_ids": self._recorded_prompt_ids,
                "rng_state_sha256": states}

    @torch.no_grad()
    def generate_ntp(
        self, 
        question: str, 
        max_gen_len: int, 
        seed: int = 42,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Generate using standard Next-Token Prediction (NTP).
        
        Args:
            question: Input question
            max_gen_len: Maximum generation length
            seed: Random seed
            temperature: Sampling temperature
            
        Returns:
            Dictionary with generation results and metrics
        """
        if max_gen_len < 1:
            raise ValueError("max_gen_len must be positive")
        if max_gen_len > self.max_new_tokens:
            raise ValueError(f"Generation allows at most {self.max_new_tokens} new tokens")
        set_seed(seed)
        text = self.prepare_prompt(question)
        
        input_ids = self.tokenizer([text], return_tensors="pt").to(self.device).input_ids
        self._record_prompt(text, input_ids)
        
        synchronize()
        start_time = time.time()
        
        # Initial forward pass
        outputs = self.base_model.model(
            input_ids=input_ids,
            use_cache=True,
        )
        past_key_values = self._ensure_dynamic_cache(outputs.past_key_values)
        hidden_states = outputs.last_hidden_state
        
        # Get first token
        logits = self.base_model.lm_head(hidden_states)[:, -1, :]
        if temperature > 0:
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = logits.argmax(dim=-1, keepdim=True)
        
        generated_ids = [next_token.item()]
        
        # Autoregressive generation
        remaining = 0 if self._should_stop_generation(generated_ids, max_gen_len, interval=10) else max_gen_len - 1
        for _ in range(remaining):
            outputs = self.base_model.model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            hidden_states = outputs.last_hidden_state
            past_key_values = self._ensure_dynamic_cache(outputs.past_key_values)
            
            logits = self.base_model.lm_head(hidden_states)[:, -1, :]
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)
            
            generated_ids.append(next_token.item())
            
            if self._should_stop_generation(generated_ids, max_gen_len, block_finished=True, interval=10):
                break

        synchronize()
        elapsed = time.time() - start_time

        # Decode text
        generated_text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()

        return {
            "text": generated_text,
            **self._generation_record(generated_ids),
            "tokens": len(generated_ids),
            "time": elapsed,
            "tokens_per_sec": len(generated_ids) / elapsed if elapsed > 0 else 0,
            "mode": "NTP",
            "temperature": temperature,
            "total_iterations": len(generated_ids),
            "avg_tokens_per_iter": 1.0,
            "acceptance_rate": 0.0,  # N/A for NTP
        }

    @torch.no_grad()
    def _sample_token(self, logits, temperature):
        if temperature > 0:
            return torch.multinomial(F.softmax(logits / temperature, dim=-1), num_samples=1)
        return logits.argmax(dim=-1, keepdim=True)

    def _sample_head_tokens(self, hidden, temperature):
        for head in self.dualmtp_heads:
            yield self._sample_token(self._head_logits(head, hidden), temperature)

    def _draft_tokens(self, hidden, temperature, first_token=None):
        if first_token is None:
            first_token = self._sample_token(self.base_model.lm_head(hidden), temperature)
        return [first_token, *self._sample_head_tokens(hidden, temperature)]

    def _start_mtp_generation(self, question, max_gen_len, seed):
        if self.dualmtp_heads is None:
            raise ValueError("MTP heads not loaded. Use generate_ntp() or load heads first.")
        if max_gen_len < 1:
            raise ValueError("max_gen_len must be positive")
        if max_gen_len > self.max_new_tokens:
            raise ValueError(f"Generation allows at most {self.max_new_tokens} new tokens")
        set_seed(seed)
        text = self.prepare_prompt(question)
        input_ids = self.tokenizer([text], return_tensors="pt").to(self.device).input_ids
        self._record_prompt(text, input_ids)
        synchronize()
        start_time = time.time()
        outputs = self.base_model.model(input_ids=input_ids, use_cache=True)
        cache = self._ensure_dynamic_cache(outputs.past_key_values)
        return outputs.last_hidden_state, cache, start_time

    def _mtp_result(self, generated_ids, start_time, temperature, iterations,
                    proposed, accepted, mode):
        synchronize()
        elapsed = time.time() - start_time
        text = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        ).strip()
        return {
            "text": text,
            **self._generation_record(generated_ids),
            "tokens": len(generated_ids),
            "time": elapsed,
            "tokens_per_sec": len(generated_ids) / elapsed if elapsed > 0 else 0,
            "mode": mode,
            "temperature": temperature,
            "total_iterations": iterations,
            "avg_tokens_per_iter": len(generated_ids) / iterations if iterations > 0 else 0,
            "draft_proposed": proposed,
            "draft_accepted": accepted,
            "acceptance_rate": accepted / proposed if proposed > 0 else 0,
        }

    def generate_mtp(
        self, 
        question: str, 
        max_gen_len: int, 
        seed: int = 42,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Generate using Multi-Token Prediction (MTP) with speculative decoding.
        Accepts draft tokens by the paper's top-5/probability rule, with argmax
        recovery after rejection. This rule does not preserve the NTP distribution.
        """
        hidden_states, past_key_values, start_time = self._start_mtp_generation(
            question, max_gen_len, seed)
        num_heads = len(self.dualmtp_heads)
        draft_tokens = self._draft_tokens(hidden_states[:, -1, :], temperature)

        generated_ids = []
        total_draft_tokens = 0
        accepted_draft_tokens = 0
        total_iterations = 0
        
        for _ in range(max_gen_len):
            total_iterations += 1
            
            # Feed all draft tokens at once for parallel verification
            curr_input_ids = torch.cat(draft_tokens, dim=1)
            
            outputs = self.base_model.model(
                input_ids=curr_input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            hidden_states = outputs.last_hidden_state
            
            # draft_tokens[0] (from lm_head) is always accepted
            generated_ids.append(draft_tokens[0].item())
            if self._should_stop_generation(generated_ids, max_gen_len):
                break
            
            # Verify draft_tokens[1..K] using top-5 acceptance rule:
            #   accept if draft == target.argmax  OR  (draft in target.top5 AND p(draft) > 0.05)
            all_accepted = True
            stopped = False
            for i in range(num_heads):
                total_draft_tokens += 1
                h_i = hidden_states[:, i, :]
                target_logits = self.base_model.lm_head(h_i)
                draft_token_id = draft_tokens[i + 1].item()

                verified_next = target_logits.argmax(dim=-1).unsqueeze(1)  # [1,1]
                target_probs = F.softmax(target_logits, dim=-1)
                draft_prob = target_probs[0, draft_token_id].item()
                top5_tokens = target_logits.topk(5, dim=-1).indices.squeeze(0).tolist()

                is_exact = (draft_token_id == verified_next.item())
                is_top5 = (draft_token_id in top5_tokens) and (draft_prob > 0.05)

                if is_exact or is_top5:
                    generated_ids.append(draft_token_id)
                    accepted_draft_tokens += 1
                    if self._should_stop_generation(generated_ids, max_gen_len):
                        stopped = True
                        break
                else:
                    # Reject: seed next draft with target.argmax, re-draft from h_i
                    past_key_values = self._ensure_dynamic_cache(outputs.past_key_values)
                    tokens_to_remove = num_heads - i
                    if tokens_to_remove > 0:
                        max_len = past_key_values.get_seq_length() - tokens_to_remove
                        past_key_values.crop(max_len)
                    draft_tokens = self._draft_tokens(h_i, temperature, first_token=verified_next)
                    all_accepted = False
                    break
            
            if stopped:
                break
            if all_accepted:
                # All K drafts accepted — get bonus token + new drafts
                past_key_values = self._ensure_dynamic_cache(outputs.past_key_values)
                draft_tokens = self._draft_tokens(hidden_states[:, -1, :], temperature)

            if self._should_stop_generation(generated_ids, max_gen_len, block_finished=True):
                break

        return self._mtp_result(
            generated_ids, start_time, temperature, total_iterations,
            total_draft_tokens, accepted_draft_tokens, "MTP")

    def generate(
        self,
        question: str,
        max_gen_len: int,
        seed: int = 42,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Generate text using appropriate method based on whether heads are loaded.

        Automatically uses MTP if heads are loaded, otherwise NTP.
        """
        if self.dualmtp_heads is not None:
            return self.generate_mtp(question, max_gen_len, seed, temperature)
        else:
            return self.generate_ntp(question, max_gen_len, seed, temperature)
