"""Reference implementation of capped decoding for token/RNG regression tests.
"""
import re
import time
import torch
import torch.nn.functional as F

@torch.no_grad()
def generate_mtp(self, question, max_gen_len, seed=42, temperature=0.7, top_p=0.9):
    from dualmtp.models.model import set_seed
    def maybe_sync_cuda():
        pass

    set_seed(seed)
    text = self.prepare_prompt(question)
    num_heads = len(self.dualmtp_heads)
    input_ids = self.tokenizer([text], return_tensors='pt').to(self.device).input_ids
    maybe_sync_cuda()
    started = time.time()
    outputs = self.base_model.model(input_ids=input_ids, use_cache=True)
    cache = self._ensure_dynamic_cache(outputs.past_key_values)

    def draft(hidden, first=None):
        # Keep every random draw in its original order and original tensor shape.
        tokens = [] if first is None else [first]
        if first is None:
            logits = self.base_model.lm_head(hidden)
            tokens.append(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
                          if temperature > 0 else logits.argmax(dim=-1, keepdim=True))
        for head in self.dualmtp_heads:
            logits = self._head_logits(head, hidden)
            tokens.append(torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
                          if temperature > 0 else logits.argmax(dim=-1, keepdim=True))
        return torch.cat(tokens, dim=1)

    candidates = draft(outputs.last_hidden_state[:, -1, :])
    generated_ids = []
    proposed = accepted = iterations = 0
    while len(generated_ids) < max_gen_len:
        iterations += 1
        candidate_ids = candidates[0].tolist()
        outputs = self.base_model.model(input_ids=candidates, past_key_values=cache, use_cache=True)
        hidden_states = outputs.last_hidden_state
        generated_ids.append(candidate_ids[0])
        if len(generated_ids) == max_gen_len:
            break
        all_accepted = True
        for i in range(min(num_heads, max_gen_len - len(generated_ids))):
            proposed += 1
            hidden = hidden_states[:, i, :]
            logits = self.base_model.lm_head(hidden)
            token_id = candidate_ids[i + 1]
            verified_next = logits.argmax(dim=-1).unsqueeze(1)
            probabilities = F.softmax(logits, dim=-1)
            probability = probabilities[0, token_id]
            top5 = logits.topk(5, dim=-1).indices
            # Cast before comparison: the saved code compares a Python float
            # with 0.05, not a BF16-rounded threshold.
            accept = (verified_next[0, 0] == token_id) | (
                (top5 == token_id).any() & (probability.to(torch.float64) > 0.05))
            if accept.item():
                generated_ids.append(token_id)
                accepted += 1
            else:
                cache = self._ensure_dynamic_cache(outputs.past_key_values)
                cache.crop(cache.get_seq_length() - (num_heads - i))
                candidates = draft(hidden, verified_next)
                all_accepted = False
                break
        if len(generated_ids) == max_gen_len:
            break
        if all_accepted:
            cache = self._ensure_dynamic_cache(outputs.past_key_values)
            candidates = draft(hidden_states[:, -1, :])
        if generated_ids and generated_ids[-1] == self.tokenizer.eos_token_id:
            break
        if self.early_stop_patterns and len(generated_ids) > 50 and len(generated_ids) % 20 == 0:
            partial = self.tokenizer.decode(generated_ids[-80:], skip_special_tokens=True)
            if any(re.search(pattern, partial) for pattern in self.early_stop_patterns):
                break
    maybe_sync_cuda()
    elapsed = time.time() - started
    text = self.tokenizer.decode(generated_ids, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=True).strip()
    return {'text': text, 'token_ids': generated_ids, 'tokens': len(generated_ids), 'time': elapsed,
            'tokens_per_sec': len(generated_ids) / elapsed if elapsed else 0,
            'mode': 'MTP', 'temperature': temperature, 'total_iterations': iterations,
            'avg_tokens_per_iter': len(generated_ids) / iterations if iterations else 0,
            'draft_proposed': proposed, 'draft_accepted': accepted,
            'acceptance_rate': accepted / proposed if proposed else 0}
