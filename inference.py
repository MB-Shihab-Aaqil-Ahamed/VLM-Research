import wandb
wandb.login(key="aafb8a2cdb8ea4e3fb3014dfecd942d9f51c35c3")

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl.styles import Alignment
from PIL import Image as PILImage
import os

#Initialize wandb
import wandb
 
wandb.init(
    project="Prompting-Experiments",
    name="LaTeX-OCR-qwen7b",
    group="prompting-experiments",
    tags=["qwen", "ocr", "vision", "finetune"],
    notes="Testing OCR accuracy with 7B Qwen + fine-tuned prompts.",
    config={
        "learning_rate": 2e-4,
        "batch_size": 2,
        "model": "Qwen-7B-VL",
        "prompting": "handcrafted+fine-tune",
    },
)

# load data
# import itertools
# from prompt_inference_utils import evaluate_batch
# import pandas as pd
# from load_dataframe import create_image_caption_dataset

# image_folder = "/workspace/Test_data/test_dataset"
# captions_json = "/workspace/Test_data/test_set.json"

# test_dataset = create_image_caption_dataset(image_folder, captions_json)
# print(test_dataset.head())

# prompt_set = ["", 
#               "Describe &&damage 12 sedan drive’ this !!image.",
#               "an image of...", 
#               "Explain the visible damage to this vehicle. Question: What areas are affected and how severe is the damage? Answer:",
#               "You are an insurance claims assessor. Provide a detailed description of the car’s condition.",
#               "This \<part\_1> of the car has \<damage_type\_1> . The severity appears to be \<severity\_1>. Additional notes: \<text\_1>.",
#               "Describe the damage in the following format – Damage Type: \_\_\_; Affected Part: \_\_\_; Severity: \_\_\_; Notes: \_\_\_"
#               ]
# PROMPT_LIST = [prompt_set for i in range(10)]

# samples = [3,5,7,9,12,13,22,24,35,38]

# # Set this to false for the CarDD dataset
# multiple_refs = False

# all_results, Inference_time, Vram_usages= evaluate_batch(PROMPT_LIST,test_dataset,samples, multiple_refs)

import itertools
from prompt_inference_utils import evaluate_batch
import pandas as pd
from datasets import load_dataset, load_from_disk
import json 
# with open('/workspace/dataset_flickr30k.json', 'r') as f:
#     json_data = json.load(f)

# image_entries = json_data['images']
# test_filenames = [image['filename'] for image in image_entries if image['split'] == 'test'][:50]

# flickr30k_test = load_dataset("nlphuji/flickr30k", split="test")
# test_dataset = flickr30k_test.filter(lambda example: example['filename'] in test_filenames)

# print("Filtered test Dataset:")
# print(test_dataset)

# import os
# from openpyxl import Workbook, load_workbook
# from openpyxl.drawing.image import Image as ExcelImage
# from PIL import Image as PILImage
# from io import BytesIO

# def log_prompt_metrics_to_excel(
#     samples: list,
#     model_name: str,
#     results: list,
#     inference_times: list,
#     vram_usages: list,
#     test_dataset,
#     output_excel_path: str = "prompt_tuning_results_flickr_qwen.xlsx",
#     prompts: list = None,
#     img_folder: str = "/workspace/Test_data/test_dataset",
# ):
#     if prompts is None:
#         prompts = []

#     # Load or create Excel file
#     if os.path.exists(output_excel_path):
#         wb = load_workbook(output_excel_path)
#         ws = wb.active
#     else:
#         wb = Workbook()
#         ws = wb.active
#         ws.title = "Prompt Evaluation"
#         headers = [
#             "Model", "Image ID", "Image", "Original Captions",
#             "Prompt", "Output", "Inference Time (s)", "VRAM Used (GB)",
#             "CIDEr", "SPICE", "Cosine Similarity"
#         ]
#         ws.append(headers)

#     for img_id in samples:
#         start_row = ws.max_row + 1

#         # pull metadata
#         row = test_dataset.loc[img_id]
#         filename = row['filename']
#         image_path = os.path.join(img_folder, filename)
#         original_caption = row["caption"]
#         original_caption_text = "\n".join(original_caption) if isinstance(original_caption, list) else str(original_caption)

#         print(f"[INFO] Logging for image ID: {img_id}")

#         for i, prompt in enumerate(prompts):
#             ws.append([
#                 model_name,
#                 img_id,
#                 "",  # Placeholder for image
#                 original_caption_text,
#                 prompt,
#                 results[img_id][i]["generated"][0],
#                 inference_times[img_id][i],
#                 vram_usages[img_id][i],
#                 results[img_id][i]["CIDEr"],
#                 results[img_id][i]["SPICE"],
#                 results[img_id][i]["semantic_similarity"],
#             ])

#         end_row = start_row + len(prompts) - 1
#         for col in ["A", "B", "C", "D"]:
#             ws.merge_cells(f"{col}{start_row}:{col}{end_row}")

#         # embed image into cell C{start_row}
#         if os.path.exists(image_path):
#             try:
#                 print(f"[INFO] Embedding image from path: {image_path}")
#                 pil_img = PILImage.open(image_path)
#                 pil_img.thumbnail((150, 150))

#                 # Save the thumbnail to a buffer
#                 buffer = BytesIO()
#                 pil_img.save(buffer, format='PNG')
#                 buffer.seek(0)

#                 excel_img = ExcelImage(buffer)
#                 excel_img.width = 150
#                 excel_img.height = 150
#                 excel_img.anchor = f"C{start_row}"
#                 ws.add_image(excel_img)
#             except Exception as e:
#                 print(f"[ERROR] Could not embed image for {img_id}: {e}")
#         else:
#             print(f"[WARNING] Image path does not exist: {image_path}")

#         print(f"✅ Logged {len(prompts)} prompts for image {img_id} (rows {start_row}–{end_row})")

#     wb.save(output_excel_path)
    
#     print(f"✅ Workbook saved to {output_excel_path}")
#     # Build and return a wandb.Table for preview
#     table = wandb.Table(columns=["image", "text", "prediction"])
#     count = 0
#     for img_id in samples:
#         if count >= len(samples) * len(prompts):
#             break
#         entry = test_dataset.loc[img_id]
#         filename = entry['filename']
#         image_path = os.path.join(img_folder, filename)
#         for i, prompt in enumerate(prompts):
#             pred = results[img_id][i]["generated"][0]
#             table.add_data(wandb.Image(image_path), prompt, pred)
#             count += 1
#             if count >= len(samples) * len(prompts):
#                 break
#     return table
#     wb.save(output_excel_path)
#     print(f"✅ Workbook saved to {output_excel_path}")

# table = log_prompt_metrics_to_excel(samples, 
#                             "Qwen-7B-VL",
#                             all_results,
#                             Inference_time,
#                             Vram_usages,
#                             test_dataset,
#                             output_excel_path="CarDD_pixtral.xlsx",
#                             prompts=prompt_set,
#                             img_folder="/workspace/Test_data/test_dataset")

# wandb.log({"HC and FT predictions": table})

# load subset
flickr_subset = load_from_disk("/workspace/data/filtered_dataset")
print(len(flickr_subset))

prompt_set_0 = ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a nature trail guide. Describe what’s happening in this scene to someone preparing for their first family hike.",
               "There is a <text_1> walking on a <text_2> in this image.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_1= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a food critic observing customer service at cafes. Describe the interaction happening in this scene.",
               "A <text_1> is standing beside a <text_2> who is sitting down at a table.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_2= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a weather reporter documenting children’s routines during rainy mornings. Describe what’s going on in this image.",
               "<text_1> are walking with <text_2> in the rain.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_3= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a journalist covering a small-town parade. Describe the role and setting of the clown in this festive scene.",
               "A <text_1> with bright makeup and colorful clothes stands near a <text_2> during an event.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_4= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a winter sports photographer recounting a joyful moment you captured. Describe the scene with vivid detail.",
               "Two <text_1> are sitting on a snowy slope with their arms <text_2>.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_5= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a market researcher documenting traditional grocery stores. Describe what the boy is doing and what the store looks like.",
               "A <text_1> is behind a counter filled with <text_2> in a small shop.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_6= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are an IT workplace culture analyst. Describe the work environment and team dynamic shown in this image.",
               "A <text_1> is using a laptop at a desk while two <text_2> are in the background.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_7= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a canine trainer assessing a working dog’s field behavior. Describe the dog’s posture and role based on the scene..",
               "A <text_1> is wearing a vest and holding a <text_2> in its mouth.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_8= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a cultural anthropologist documenting traditional street labor. Describe what the person is doing and how they are carrying the items.",
               "A <text_1> is walking while carrying <text_2> suspended from a pole.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
prompt_set_9= ["", 
              "How many people are playing soccer in this scene?",
               "An image of...", 
               "You are a museum docent giving a tour. Describe the activity of the woman in the context of the art gallery.",
               "A <text_1> is painting a replica of an artwork in front of <text_2>.",
               "Describe using format - Subject:  \_\_\_; Activity:  \_\_\_; Environment:  \_\_\_; Additional Notes: \_\_\_;"
               ]
PROMPT_LIST = [prompt_set_0, prompt_set_1, prompt_set_2, prompt_set_3, prompt_set_4, prompt_set_5, prompt_set_6, prompt_set_7, prompt_set_8, prompt_set_9]

# samples = [2500, 2501, 2502, 2503, 2504, 2505, 2506, 2507, 2508, 2509]
samples = [0,1,2,3,4,5,6,7,8,9]

multiple_refs = True

results, inference_times, vram_usage = evaluate_batch(PROMPT_LIST,flickr_subset,samples, multiple_refs)
# dfs = evaluate_batch(PROMPT_LIST,flickr30k_test,samples, multiple_refs)

import os
import sys
import subprocess
import wandb
import pandas as pd
from io import BytesIO
from PIL import Image as PILImage

# Ensure XlsxWriter is installed for Excel image embedding
try:
    import xlsxwriter
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "XlsxWriter"])
    import xlsxwriter


def log_prompt_metrics_to_excel(
    samples: list,
    model_name: str,
    results: list,
    inference_times: list,
    vram_usages: list,
    test_dataset,
    output_excel_path: str = "prompt_tuning_results_flickr_qwen.xlsx",
    prompts: list = None,
):
    """
    Logs prompt evaluation metrics to an Excel file with images and returns a wandb.Table for preview.
    Embeds in-memory PIL images via XlsxWriter's insert_image and wraps caption text.
    """
    if prompts is None:
        prompts = []

    # Build rows for DataFrame
    rows = []
    for img_id in samples:
        entry = test_dataset[img_id]
        pil_img = entry['image']
        if not isinstance(pil_img, PILImage.Image):
            pil_img = PILImage.fromarray(pil_img)
        raw_caption = entry['caption']
        caption_text = "\n".join(str(c) for c in raw_caption) if isinstance(raw_caption, list) else str(raw_caption)
        for i, prompt in enumerate(prompts):
            gen = results[img_id][i]["generated"][0]
            rows.append({
                "Model": model_name,
                "Image ID": img_id,
                "Image": pil_img,
                "Original Captions": caption_text,
                "Prompt": prompt,
                "Output": gen,
                "Inference Time (s)": inference_times[img_id][i],
                "VRAM Used (GB)": vram_usages[img_id][i],
                "CIDEr": results[img_id][i].get("CIDEr"),
                "SPICE": results[img_id][i].get("SPICE"),
                "Cosine Similarity": results[img_id][i].get("semantic_similarity"),
            })
    df = pd.DataFrame(rows)

    # Write to Excel using XlsxWriter engine
    with pd.ExcelWriter(output_excel_path, engine='xlsxwriter') as writer:
        df_to_save = df.drop(columns=['Image'])
        df_to_save.to_excel(writer, sheet_name='Prompt Evaluation', index=False)
        workbook  = writer.book
        worksheet = writer.sheets['Prompt Evaluation']
        # formats
        wrap_format = workbook.add_format({'text_wrap': True, 'valign': 'top'})
        # set column widths
        worksheet.set_column('A:A', 15)
        worksheet.set_column('B:B', 12)
        worksheet.set_column('C:C', 18, wrap_format)
        worksheet.set_column('D:D', 30, wrap_format)
        worksheet.set_column('E:J', 20)
        
        # Determine number of prompts per image
        num_prompts = len(prompts)
        # Merge cells for Model, Image ID, and Original Captions columns per image
        for idx in range(len(samples)):
            start_row = 1 + idx * num_prompts
            end_row = start_row + num_prompts - 1
            # Merge columns A (Model), B (Image ID), C (Original Captions), D (Prompt?)
            for col in range(0, 4):  # 0-indexed columns A-D
                value = df_to_save.iat[idx * num_prompts, col]
                worksheet.merge_range(start_row, col, end_row, col, value, wrap_format)
        
        # Insert images into column C (2)
        for row_num, img in enumerate(df['Image'], start=1):  # header at row 0
            thumb = img.copy().convert('RGB')
            thumb.thumbnail((150,150), PILImage.LANCZOS)
            buf = BytesIO()
            thumb.save(buf, format='PNG')
            buf.seek(0)
            worksheet.set_row(row_num, 110)
            worksheet.insert_image(row_num, 2, None, {'image_data': buf, 'x_scale':1, 'y_scale':1})
    # Save handled by context manager


    # Build and return wandb.Table for preview
    table = wandb.Table(columns=["image", "text", "prediction"])
    for img_id in samples:
        entry = test_dataset[img_id]
        img = entry['image']
        if not isinstance(img, PILImage.Image):
            img = PILImage.fromarray(img)
        for i, prompt in enumerate(prompts):
            pred = results[img_id][i]["generated"][0]
            table.add_data(wandb.Image(img), prompt, pred)
    return table
    wb.save(output_excel_path)
    print(f"✅ Workbook saved to {output_excel_path}")

table = log_prompt_metrics_to_excel(samples, 
                            "Qwen-7B-VL",
                            results,
                            inference_times, 
                            vram_usage,
                            flickr_subset,
                            output_excel_path="flickr_qwen.xlsx",
                            prompts=prompt_set_0)

wandb.log({"HC and FT predictions": table})

wandb.finish()