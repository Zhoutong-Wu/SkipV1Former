import os
import torch
from transformers import LlamaConfig
#from peft_pretraining.modeling_llama_skip_n import LlamaForCausalLM
from peft_pretraining.modeling_llama import LlamaForCausalLM
import argparse
import torch
import logging

# Use standard logging to avoid external dependency on 'loguru'.
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
from tqdm import tqdm
import time

def get_args():
    parser = argparse.ArgumentParser("Inference benchmark")
    parser.add_argument('--device',         type=str,   default='cuda:0')
    parser.add_argument('--batch_size',     type=int,   default=1)
    parser.add_argument('--prefill_len',    type=int,   default=100)
    parser.add_argument('--gen_steps',      type=int,   default=200)
    parser.add_argument('--throughput_tokens', type=int, default=200)
    parser.add_argument('--warmup_steps',   type=int,   default=20)
    parser.add_argument('--fp16',           action='store_true')
    parser.add_argument('--use_argmax',     action='store_true')
    return parser.parse_args()

def measure_param_memory(model):
    """Return model parameter memory footprint in MB."""
    return sum(p.numel()*p.element_size() for p in model.parameters())/(1024**2)

def warmup(model, input_ids, attention_mask, steps):
    for _ in range(steps):
        with torch.no_grad():
            _ = model(input_ids=input_ids,
                      attention_mask=attention_mask,
                      use_cache=True)

def measure_prefill_new(model, input_ids, attention_mask):
    """
    Perform the prefill step once and return past_key_values and latency (ms).
    """
    # Create CUDA events
    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)
    times = 50
    # Record start
    torch.cuda.synchronize()
    start_event.record()

    for _ in range(times):
        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True
            )

    # Record end and synchronize
    end_event.record()
    torch.cuda.synchronize()

    # Compute elapsed time (ms)
    t_ms = start_event.elapsed_time(end_event)
    t_ms = t_ms / times  # Average over the number of iterations

    return out.past_key_values, t_ms

def measure_prefill(model, input_ids, attention_mask):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = model(input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True)
    torch.cuda.synchronize()
    t_ms = (time.time()-t0)*1000
    return out.past_key_values, t_ms

def measure_kv_cache(model, input_ids, attention_mask, steps, use_argmax):
    """
        Generate `steps` tokens using past_key_values and measure KV cache growth.

        Returns:
            - kv_sizes: list of KV cache size in MB after each step
            - avg_delta: average per-step KV cache increase in MB
    """
    peak_alloc = 0
    peak_resv  = 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # initial prefill to get past_key_values
    param_base = torch.cuda.memory_allocated()
    past, _ = measure_prefill(model, input_ids, attention_mask)
    del _
    torch.cuda.empty_cache() 
    torch.cuda.synchronize()
    mem_after_prefill = torch.cuda.memory_allocated()
    kv_base = mem_after_prefill - param_base

    kv_sizes = []
    generated = None
    for step in range(steps):
        if generated is None:
            token = input_ids[:, -1:].clone()
        else:
            token = generated
        with torch.inference_mode():
            out = model(input_ids=token,
                        past_key_values=past,
                        use_cache=True)
        past = out.past_key_values  # update cache
        # record memory
        torch.cuda.synchronize()
        curr = torch.cuda.memory_allocated() - param_base
        kv_sizes.append((curr - kv_base)/ (1024**2))
        
        alloc = torch.cuda.max_memory_allocated()
        resv  = torch.cuda.max_memory_reserved()
        peak_alloc = max(peak_alloc, alloc)
        peak_resv  = max(peak_resv, resv)

        # prepare next token id
        if use_argmax:
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        else:
            nxt = torch.randint(0, model.config.vocab_size,
                                (input_ids.size(0),1), device=input_ids.device)
        generated = nxt

    # compute average increase per step
    deltas = [kv_sizes[0]] + [kv_sizes[i] - kv_sizes[i-1] for i in range(1, len(kv_sizes))]
    avg_delta = sum(deltas) / len(deltas)
    logger.info(f"Peak memory allocated during generation: {peak_alloc/1024**2:.1f} MB")
    logger.info(f"Peak memory reserved during generation : {peak_resv/1024**2:.1f} MB")
    return kv_sizes, avg_delta

def measure_kv_cache_breakdown(model, input_ids, attention_mask, steps, use_argmax):
    """
        Generate `steps` tokens using past_key_values and return cache metrics and memory breakdown.

        Returns:
            - kv_sizes: list of KV cache size (MB) after each step
            - avg_delta: average per-step KV cache increase (MB)
            - breakdown: (param_MB, kv_MB, activation_peak_MB, other_reserved_MB)
    """
    # Clear and sync
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # 1. Measure parameters
    param_base = torch.cuda.memory_allocated()

    # Prefill to build base KV cache
    past, _ = measure_prefill(model, input_ids, attention_mask)
    del _
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    mem_after_prefill = torch.cuda.memory_allocated()
    kv_base = mem_after_prefill - param_base  # bytes

    kv_sizes = []
    peak_alloc = 0
    peak_resv = 0
    generated = None

    for step in range(steps):
        # Prepare input token
        token = input_ids[:, -1:] if generated is None else generated

        # Reset peak trackers for this forward
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            out = model(input_ids=token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        torch.cuda.synchronize()

        # Record steady-state KV cache
        curr_alloc = torch.cuda.memory_allocated()
        kv_sizes.append((curr_alloc - param_base - kv_base) / (1024**2))

        # Record peak allocations
        peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated())
        peak_resv = max(peak_resv, torch.cuda.max_memory_reserved())

        # Generate next token
        if use_argmax:
            generated = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        else:
            generated = torch.randint(0, model.config.vocab_size,
                                      (input_ids.size(0), 1), device=input_ids.device)

    # Compute average per-step increase
    deltas = [kv_sizes[0]] + [kv_sizes[i] - kv_sizes[i-1] for i in range(1, len(kv_sizes))]
    avg_delta = sum(deltas) / len(deltas)

    # Breakdown calculations (convert bytes to MB)
    param_MB = param_base / (1024**2)
    kv_MB = kv_base / (1024**2)
    act_MB = (peak_alloc - mem_after_prefill) / (1024**2)
    other_reserved_MB = (peak_resv - peak_alloc) / (1024**2)

    logger.info(f"Memory breakdown (MB): params={param_MB:.1f}, kv={kv_MB:.1f}, "
                f"activations={act_MB:.1f}, other_reserved={other_reserved_MB:.1f}")

    return kv_sizes, avg_delta, (param_MB, kv_MB, act_MB, other_reserved_MB)

def measure_throughput_new(model, input_ids, attention_mask, total_tokens, use_argmax):
    """
    Measure throughput (tokens/sec) by generating `total_tokens` autoregressively.
    """
    # 1) Prefill once to get past_key_values (and warm GPU context if not done already)
    warmup(model, input_ids, attention_mask, 10)
    past, _ = measure_prefill(model, input_ids, attention_mask)
    generated = None
    times = 5
    # 2) Prepare CUDA events for measurement
    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    # Record start of generation loop
    torch.cuda.synchronize()  # ensure all previous work is done
    start_event.record()    

    for i in range(times):
        for _ in range(total_tokens):
            token = generated if generated is not None else input_ids[:, -1:].clone()
            with torch.inference_mode():
                out = model(input_ids=token,
                            past_key_values=past,
                            use_cache=True)
            past = out.past_key_values

            if use_argmax:
                generated = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            else:
                generated = torch.randint(
                    0, model.config.vocab_size,
                    (input_ids.size(0), 1),
                    device=input_ids.device
                )

    # Record end and compute elapsed time
    end_event.record()        
    torch.cuda.synchronize()
    # Get elapsed time in milliseconds
    elapsed_ms = start_event.elapsed_time(end_event)
    elapsed_ms = elapsed_ms / times
    # Convert to tokens/sec
    tokens_per_sec = total_tokens / (elapsed_ms / 1000.0)
    return tokens_per_sec

def measure_throughput(model, input_ids, attention_mask, total_tokens, use_argmax):
    """
    Measure throughput using past_key_values (tokens/sec).
    """
    past, _ = measure_prefill(model, input_ids, attention_mask)
    generated = None
    mask = attention_mask
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(total_tokens):
        if generated is None:
            token = input_ids[:, -1:].clone()
        else:
            token = generated
        with torch.inference_mode():
            out = model(input_ids=token,
                        past_key_values=past,
                        use_cache=True)
        past = out.past_key_values
        if use_argmax:
            generated = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        else:
            generated = torch.randint(0, model.config.vocab_size,
                                      (input_ids.size(0),1),
                                      device=input_ids.device)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    return total_tokens/elapsed

def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Model configuration and instantiation
    # config = LlamaConfig(
    #     vocab_size=32000,
    #     hidden_size=768,
    #     num_hidden_layers=12,
    #     num_attention_heads=12,
    #     intermediate_size=2048,
    #     max_position_embeddings=1024,
    #     rms_norm_eps=1e-6,
    #     initializer_range=0.02,
    # )
    # config = LlamaConfig(
    #     vocab_size=32000,
    #     hidden_size=1024,
    #     num_hidden_layers=24,
    #     num_attention_heads=16,
    #     intermediate_size=2736,
    #     max_position_embeddings=1024,
    #     rms_norm_eps=1e-6,
    #     initializer_range=0.02,
    # )
    
    # config = LlamaConfig(
    #     vocab_size=32000,
    #     hidden_size=2048,
    #     num_hidden_layers=24,
    #     num_attention_heads=32,
    #     intermediate_size=5461,
    #     max_position_embeddings=1024,
    #     rms_norm_eps=1e-6,
    #     initializer_range=0.02,
    # )
    
    # config = LlamaConfig(
    #     vocab_size=32000,
    #     hidden_size=2560,
    #     num_hidden_layers=32,
    #     num_attention_heads=32,
    #     intermediate_size=6848,
    #     max_position_embeddings=1024,
    #     rms_norm_eps=1e-6,
    #     initializer_range=0.02,
    # )
    
    config = LlamaConfig(
        vocab_size=32000,
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        intermediate_size=11008,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
    )
    
    # config = LlamaConfig(
    #     vocab_size=32000,
    #     hidden_size=5120,
    #     num_hidden_layers=40,
    #     num_attention_heads=40,
    #     intermediate_size=13824,
    #     max_position_embeddings=2048,
    #     rms_norm_eps=1e-6,
    #     initializer_range=0.02,
    # )
    
    model = LlamaForCausalLM(config)
    if args.fp16:
        model.half()
    model.to(device).eval()

    # Prepare inputs
    B, L = args.batch_size, args.prefill_len
    input_ids = torch.randint(0, config.vocab_size, (B, L),
                              device=device)
    attention_mask = torch.ones((B, L), device=device, dtype=torch.long)

    logger.info("=== Inference Benchmark ===")
    # logger.info(f"Parameter mem : {measure_param_memory(model):.1f} MB")
    # warm-up
    warmup(model, input_ids, attention_mask, args.warmup_steps)

    # prefill timing
    past, pre_ms = measure_prefill_new(model, input_ids, attention_mask)
    logger.info(f"Prefill ({L} tokens) time: {pre_ms:.1f} ms")

    # Measure KV cache growth
    kv_sizes, per_step = measure_kv_cache(
        model, input_ids, attention_mask,
        args.gen_steps, args.use_argmax
    )
    total_kv = kv_sizes[-1]
    logger.info(f"KV cache total   : {total_kv:.1f} MB after {args.gen_steps} steps")
    logger.info(f"KV cache/step    : {per_step:.3f} MB")
    
    # Theoretical KV size estimation for comparison
    elem_bytes = 2 if args.fp16 else 4
    theo_per_step = (args.batch_size *
                     2 * config.num_hidden_layers *
                     config.hidden_size * elem_bytes) / (1024**2)
    theo_total = theo_per_step * args.gen_steps
    logger.info(f"Theoretical per-step KV: {theo_per_step:.3f} MB")
    logger.info(f"Theoretical total KV   : {theo_total:.2f} MB")

    # throughput
    thr = measure_throughput_new(
        model, input_ids, attention_mask,
        args.throughput_tokens, args.use_argmax
    )
    logger.info(f"Throughput       : {thr:.1f} tokens/sec")

if __name__ == "__main__":
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    main()