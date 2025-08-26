from unsloth import FastVisionModel  # FastLanguageModel for LLMs
from transformers import TextIteratorStreamer
import threading
from sentence_transformers import SentenceTransformer, util
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.cider.cider   import Cider
from pycocoevalcap.spice.spice   import Spice
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
import pandas as pd
from cider import Cider
import time
import torch

PICKLE_PATH = "/workspace/flickr-df.p"  # Path to the CarDD validation DataFrame
# --- Load model ---
print("🔄 Loading vision-language model...")
model, tokenizer = FastVisionModel.from_pretrained(
    "/workspace/flickr_qw_finetune", # select the model you want to use if it's finetuned upload the model and add the file path
    load_in_4bit=True,  # Use 4bit to reduce memory use. False for 16bit LoRA.
    use_gradient_checkpointing="unsloth",  # True or "unsloth" for long context
)
model.eval()
print("✅ Model loaded successfully.")

# --- Load scorer ---
print("🔄 Loading sentence transformer for scoring...")
scorer = SentenceTransformer("all-MiniLM-L6-v2").to("cuda")
print("✅ Sentence transformer loaded.")

# this code is specifically for dataset with multiple reference captions

def get_similarity_score(reference_captions, generated_caption):
    try:
        total_score = 0.0
        for caption in reference_captions:
            ref_embed = scorer.encode(caption, convert_to_tensor=True)
            gen_embed = scorer.encode(generated_caption, convert_to_tensor=True)
            score = util.cos_sim(gen_embed, ref_embed).item()
            total_score += score

        avg_score = total_score / len(reference_captions) if reference_captions else 0.0
        return avg_score
        
    except Exception as e:
        return 0.0


def score_per_image(refs, hypos):
    """
    refs: dict[int, List[str]]
    hypos: dict[int, List[str]]  (one hypo per id)
    returns: dict[id, {METEOR: float, CIDEr: float, SPICE: float}]
    """
    scorers = [
        (Meteor(), "METEOR"),
        (Spice(),  "SPICE")
    ]
    
    ptb = PTBTokenizer()
    refs_wrapped  = {i:[{"caption":c} for c in caps] for i, caps in refs.items()}
    hypos_wrapped = {i:[{"caption":hypos[i][0]}]  for i in hypos}
    refs_tok  = ptb.tokenize(refs_wrapped)
    hypos_tok = ptb.tokenize(hypos_wrapped)
    
    all_scores = {}
    for scorer, name in scorers:
        avg_score, per_image_scores = scorer.compute_score(refs_tok, hypos_tok)

        for idx, img_id in enumerate(hypos_tok.keys()):
            all_scores.setdefault(img_id, {})

            if name == "SPICE":
                # per_image_scores[idx] is a dict of categories → {f,p,r}
                f_all = per_image_scores[idx].get("All", {}).get("f", 0.0)
                all_scores[img_id][name] = f_all
            else:
                # METEOR and CIDEr return floats per image
                all_scores[img_id][name] = per_image_scores[idx]
    
    return all_scores

def evaluate_cider(hypos, refs):
    gts = {str(i): refs[i] for i in refs}

    res = [{"image_id": str(i), "caption": hypos[i]} for i in hypos]
   
    # Evaluate
    cider = Cider()
    score, individual_scores = cider.compute_score(gts, res, PICKLE_PATH)
    print(f"🎯 CIDEr score: {score:.4f}")

    return score, individual_scores

def run_inference(image, model, tokenizer, instruction):
    """
    Runs inference on `image` + `instruction` through `model`/`tokenizer`,
    and returns:
      - generated_caption (str)
      - inference_time_s (float)
      - peak_vram_mb (float)
    """
    print(f"🧠 Running inference with instruction: {instruction}")
    try:
        # Build the chat prompt
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": instruction}
            ]}
        ]
        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        print(f"📝 Tokenized prompt: {input_text[:100]}...")

        # Prepare inputs and move to CUDA
        inputs = tokenizer(image, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
        inputs.pop("token_type_ids", None)

        # Reset CUDA memory stats so we can track this run’s peak
        torch.cuda.reset_peak_memory_stats(device="cuda")

        # Start timing
        t_start = time.time()

        # Set up the streamer and launch generation in a thread
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        thread = threading.Thread(
            target=model.generate,
            kwargs={
                **inputs,
                "streamer": streamer,
                "max_new_tokens": 128,
                "use_cache": True,
                "temperature": 1.0,
                "min_p": 0.1
            }
        )
        thread.start()

        # Collect tokens
        generated_caption = ""
        for token in streamer:
            generated_caption += token

        # Ensure generation is done
        thread.join()

        # Stop timing
        t_end = time.time()
        inference_time_s = t_end - t_start

        # Peak VRAM usage in bytes → convert to MiB
        peak_vram_bytes = torch.cuda.max_memory_allocated(device="cuda")
        peak_vram_mb = peak_vram_bytes / (1024 ** 2)

        # Logging
        # print(f"✅ Generated caption: {generated_caption.strip()}")
        # print(f"⏱️  Inference time: {inference_time_s:.3f} s")
        # print(f"🧮 Peak VRAM usage: {peak_vram_mb:.1f} MB")

        return generated_caption.strip(), inference_time_s, peak_vram_mb

    except Exception as e:
        print(f"❌ Error during inference: {e}")
        # On error, return empty caption and zeros
        return "", 0.0, 0.0

def evaluate_sample(prompts, sample, multiple_refs):
    """
    prompts: list of instructions to evaluate
    sample: the sample to evaluate (a row from the DataFrame)
    """
    # print(f"\n🔍 Starting evaluation for sample with reference: {sample['caption']}")
    hypos = dict()
    cosine_scores = []
    if multiple_refs:
        ref_cap_list = sample['caption']
    else:
        ref_cap_list = [sample['caption']]
    refs = {i: ref_cap_list for i in range(len(prompts))}
    vram_usage = dict()
    inference_times = dict()

    for i, prompt in enumerate(prompts):
        print(f"🧪 Evaluating instruction {i+1}/{len(prompts)}: '{prompt}'")
        pred, inference_time, peak_vram = run_inference(sample['image'], model, tokenizer, prompt)
        cos_score = get_similarity_score(ref_cap_list, pred)
        # print(f"🔹 Semantic similarity: {cos_score:.4f}")
        cosine_scores.append(cos_score)
        inference_times[i] = inference_time
        vram_usage[i] = peak_vram
        hypos[i] = [pred]

    print("📊 Scoring predictions with COCO metrics...")
    coco_scores = score_per_image(refs, hypos)
    score, cider_scores = evaluate_cider(hypos, refs)
    metrics = {}
    for i, prompt in enumerate(prompts):
        metrics[i] = {
            "generated": hypos[i],
            "semantic_similarity": cosine_scores[i],
            "METEOR": coco_scores[i].get("METEOR", 0.0),
            "CIDEr": cider_scores[i],
            "SPICE": coco_scores[i].get("SPICE", 0.0),
        }

    
    return metrics, inference_times, vram_usage


def evaluate_batch(prompts_list, val_data, indexes, multiple_refs=True):
    """
    prompts_list: list of instructions to evaluate
    val_data: DataFrame with ['image', 'caption'] columns,
    indexes: list of indexes to sample from val_data
    """
    print("🚀 Starting batch evaluation...")
    all_results = {}
    Inference_time = {}
    Vram_usages = {}
    for i, (index, prompts) in enumerate(zip(indexes, prompts_list)):
        print(f"\n📦 Evaluating sample {i+1}/{len(indexes)} at index {index}...")
        if multiple_refs:
            results, inference_times, vram_usage = evaluate_sample(prompts, val_data[index],multiple_refs)
        else:
            results, inference_times, vram_usage = evaluate_sample(prompts, val_data.loc[index],multiple_refs)
        all_results[index] = results
        Inference_time[index] = inference_times
        Vram_usages[index] = vram_usage

    # print("\n🔄 Transposing results by prompt...")
    # transposed = list(map(list, zip(*all_results)))

    # print(f"📁 Creating {len(transposed)} DataFrames (one per prompt)...")
    # dfs = [pd.DataFrame(rows) for rows in transposed]

    print("✅ Batch evaluation complete!")
    return all_results, Inference_time, Vram_usages

