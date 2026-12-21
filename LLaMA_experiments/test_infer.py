"""Inference benchmark for LLaMA-style models (paper Figs. 6 and 7).

Measures prefill latency, KV-cache growth, peak memory and decoding throughput.

* ``--model_type base`` benchmarks the standard MHA LLaMA model
  (``peft_pretraining/modeling_llama.py``).
* ``--model_type skip`` benchmarks SkipV1Former with the cache-efficient
  implementation (``peft_pretraining/modeling_llama_skip_n.py``), which only
  stores half of the Value heads per layer beyond the first one and rebuilds
  the full Value from layer 0's cached heads during decoding.

Example:
    python test_infer.py --model_type base --model_config configs/llama_1b.json \
        --prefill_len 100 --gen_steps 200 --batch_size 1
"""

import argparse
import logging
import time

import torch
from transformers import LlamaConfig

# Use standard logging to avoid an external dependency on 'loguru'.
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


def get_args():
    parser = argparse.ArgumentParser("Inference benchmark")
    parser.add_argument('--model_type', type=str, default='base', choices=['base', 'skip'],
                        help="'base': standard MHA LLaMA; 'skip': SkipV1Former (cache-efficient).")
    parser.add_argument('--model_config', type=str, default='configs/llama_7b.json',
                        help="Path to a LLaMA config json (see configs/).")
    parser.add_argument('--device',         type=str,   default='cuda:0')
    parser.add_argument('--batch_size',     type=int,   default=1)
    parser.add_argument('--prefill_len',    type=int,   default=100)
    parser.add_argument('--gen_steps',      type=int,   default=200)
    parser.add_argument('--throughput_tokens', type=int, default=200)
    parser.add_argument('--warmup_steps',   type=int,   default=20)
    parser.add_argument('--max_position_embeddings', type=int, default=None,
                        help="Optional override; by default large enough for prefill + generation.")
    parser.add_argument('--fp16',           action='store_true')
    parser.add_argument('--use_argmax',     action='store_true')
    return parser.parse_args()


def measure_param_memory(model):
    """Return model parameter memory footprint in MB."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)


def warmup(model, input_ids, attention_mask, steps):
    for _ in range(steps):
        with torch.no_grad():
            _ = model(input_ids=input_ids,
                      attention_mask=attention_mask,
                      use_cache=True)


def measure_prefill(model, input_ids, attention_mask, times=50):
    """Perform the prefill step and return past_key_values and average latency (ms)."""
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    for _ in range(3):
        with torch.inference_mode():
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

    torch.cuda.synchronize()
    start_event.record()
    for _ in range(times):
        with torch.inference_mode():
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    end_event.record()
    torch.cuda.synchronize()

    t_ms = start_event.elapsed_time(end_event) / times
    return out.past_key_values, t_ms


def measure_kv_cache(model, input_ids, attention_mask, steps, use_argmax):
    """Decode `steps` tokens with past_key_values and measure KV-cache growth (MB)."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    param_base = torch.cuda.memory_allocated()
    past, _ = measure_prefill(model, input_ids, attention_mask)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    kv_base = torch.cuda.memory_allocated() - param_base

    kv_sizes = []
    generated = None
    for step in range(steps):
        token = input_ids[:, -1:].clone() if generated is None else generated
        with torch.inference_mode():
            out = model(input_ids=token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        torch.cuda.synchronize()
        curr = torch.cuda.memory_allocated() - param_base
        kv_sizes.append((curr - kv_base) / (1024 ** 2))

        if use_argmax:
            generated = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        else:
            generated = torch.randint(0, model.config.vocab_size,
                                      (input_ids.size(0), 1), device=input_ids.device)

    deltas = [kv_sizes[0]] + [kv_sizes[i] - kv_sizes[i - 1] for i in range(1, len(kv_sizes))]
    avg_delta = sum(deltas) / len(deltas)
    logger.info(f"Peak memory allocated during generation: {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MB")
    logger.info(f"Peak memory reserved during generation : {torch.cuda.max_memory_reserved() / 1024 ** 2:.1f} MB")
    return kv_sizes, avg_delta


def measure_throughput(model, input_ids, attention_mask, total_tokens, use_argmax, times=5):
    """Measure decoding throughput (tokens/sec) with past_key_values."""
    warmup(model, input_ids, attention_mask, 10)
    past, _ = measure_prefill(model, input_ids, attention_mask)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_event.record()

    for _ in range(times):
        cur_past = past
        generated = None
        for _ in range(total_tokens):
            token = generated if generated is not None else input_ids[:, -1:].clone()
            with torch.inference_mode():
                out = model(input_ids=token, past_key_values=cur_past, use_cache=True)
            cur_past = out.past_key_values
            if use_argmax:
                generated = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            else:
                generated = torch.randint(0, model.config.vocab_size,
                                          (input_ids.size(0), 1), device=input_ids.device)

    end_event.record()
    torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event) / times
    return total_tokens / (elapsed_ms / 1000.0)


def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    if args.model_type == 'skip':
        from peft_pretraining.modeling_llama_skip_n import LlamaForCausalLM
    else:
        from peft_pretraining.modeling_llama import LlamaForCausalLM

    config = LlamaConfig.from_pretrained(args.model_config)
    # Ensure the rotary cache covers prefill + the longest decoding phase.
    needed_len = args.prefill_len + max(args.gen_steps, args.throughput_tokens) + 8
    if args.max_position_embeddings is not None:
        config.max_position_embeddings = args.max_position_embeddings
    elif config.max_position_embeddings < needed_len:
        config.max_position_embeddings = needed_len
    config.use_cache = True

    model = LlamaForCausalLM(config)
    if args.fp16:
        model.half()
    model.to(device).eval()

    B, L = args.batch_size, args.prefill_len
    input_ids = torch.randint(0, config.vocab_size, (B, L), device=device)
    attention_mask = torch.ones((B, L), device=device, dtype=torch.long)

    logger.info(f"=== Inference Benchmark ({args.model_type}) ===")
    logger.info(f"Parameter memory : {measure_param_memory(model):.1f} MB")
    warmup(model, input_ids, attention_mask, args.warmup_steps)

    _, pre_ms = measure_prefill(model, input_ids, attention_mask)
    logger.info(f"Prefill ({L} tokens) time: {pre_ms:.1f} ms")

    kv_sizes, per_step = measure_kv_cache(model, input_ids, attention_mask,
                                          args.gen_steps, args.use_argmax)
    logger.info(f"KV cache total   : {kv_sizes[-1]:.1f} MB after {args.gen_steps} steps")
    logger.info(f"KV cache/step    : {per_step:.3f} MB")

    elem_bytes = 2 if args.fp16 else 4
    theo_per_step = (args.batch_size * 2 * config.num_hidden_layers *
                     config.hidden_size * elem_bytes) / (1024 ** 2)
    logger.info(f"Theoretical per-step KV (baseline): {theo_per_step:.3f} MB")
    logger.info(f"Theoretical total KV   (baseline): {theo_per_step * args.gen_steps:.2f} MB")

    thr = measure_throughput(model, input_ids, attention_mask,
                             args.throughput_tokens, args.use_argmax)
    logger.info(f"Throughput       : {thr:.1f} tokens/sec")


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    main()
