import json
import os
import re

# -----------------------------
# Extract clean section names
# -----------------------------
SECTION_MAP = {
    "input1": "Chief Complaint",
    "input2": "History of Present Illness",
    "input3": "Past Medical History",
    "input4": "Family History",
    "input5": "Physical Exam",
    "input6": "Pertinent Results",
}


# ---------------------------------------------------------
# Recursively extract reasoning text + hidden InputX values
# ---------------------------------------------------------
def extract_knowledge_graph(data, reasoning_list, findings_list):
    """
    Recursively extract:
      - reasoning text (keys with $Cause_1 or $Intermedia)
      - leaf clinical findings (keys ending with $Input1..$Input6)
    """

    if isinstance(data, dict):
        for key, value in data.items():

            # -------- Extract reasoning text --------
            if "$Cause" in key or "$Intermedia" in key:
                clean_key = key.split("$")[0].strip()
                if clean_key:
                    reasoning_list.append(clean_key)

            # -------- Extract hidden inputs (leaf findings) --------
            if "$Input" in key:
                clean_key = key.split("$")[0].strip()
                if clean_key:
                    findings_list.append(clean_key)

            # -------- Recurse deeper --------
            extract_knowledge_graph(value, reasoning_list, findings_list)


# ---------------------------------------------------------
# Convert clinical note JSON file into single RAG document
# ---------------------------------------------------------
def process_single_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    clinical_text = ""
    reasoning_list = []
    findings_list = []

    # ---------------------------------------
    # 1) Extract standard sections input1–input6
    # -----------------------------------------
    for key, value in data.items():
        if key.lower().startswith("input") and key.lower() in SECTION_MAP:
            section_title = SECTION_MAP[key.lower()]
            clinical_text += f"{section_title}:\n{value.strip()}\n\n"

    # ---------------------------------------
    # 2) Extract knowledge graph (recursive)
    
    extract_knowledge_graph(data, reasoning_list, findings_list)

    # ---------------------------------------
    # 3) Add reasoning + findings to document
    # -----------------------------------------
    if reasoning_list or findings_list:
        clinical_text += "=== Clinical Reasoning Extracted ===\n"
        for r in reasoning_list:
            clinical_text += f"- {r}\n"

        clinical_text += "\n=== Additional Extracted Findings ===\n"
        for f in findings_list:
            clinical_text += f"- {f}\n"

    return clinical_text.strip(), reasoning_list, findings_list


# ---------------------------------------------------------
# Main loader — processes ALL JSON files
# ---------------------------------------------------------
def load_all_clinical_notes():
    documents = []

    for root, dirs, files in os.walk("data/Finished"):
        for file in files:
            if not file.endswith(".json"):
                continue

            filepath = os.path.join(root, file)

            try:
                text, reasoning, findings = process_single_json(filepath)
            except Exception as e:
                print(f"❌ Error parsing {filepath}: {e}")
                continue

            # Disease category = parent folder
            disease_category = root.split(os.sep)[-2]

            documents.append({
                "text": text,
                "metadata": {
                    "file": file,
                    "disease_category": disease_category,
                    "filepath": filepath,
                    "reasoning_count": len(reasoning),
                    "finding_count": len(findings)
                }
            })

    print(f"✅ Loaded {len(documents)} clinical notes")
    return documents


# ---------------------------------------------------------
# Test
# ---------------------------------------------------------
if __name__ == "__main__":
    docs = load_all_clinical_notes()

    print("\n📄 Sample Document Text:")
    print(docs[0]["text"][:600])

    print("\n📊 Metadata:")
    print(docs[0]["metadata"])
