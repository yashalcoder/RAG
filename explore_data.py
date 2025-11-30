# explore_data.py
import json
import os

# Check karo kya hai dataset mein
print("=== EXPLORING DiReCT DATASET ===\n")

# 1. Knowledge Graphs dekho
kg_folder = "data/diagnostic_kg"
kg_files = os.listdir(kg_folder)
print(f"Total Disease Categories: {len(kg_files)}")
print(f"Examples: {kg_files[:3]}\n")

# 2. Ek KG file khol kar dekho
with open(f"{kg_folder}/{kg_files[0]}", 'r') as f:
    sample_kg = json.load(f)
    print("Sample Knowledge Graph Structure:")
    print(json.dumps(sample_kg, indent=2)[:500])
    print("\n")

# 3. Clinical notes dekho
samples_folder = "data/Finished"
all_notes = []
for root, dirs, files in os.walk(samples_folder):
    for file in files:
        if file.endswith('.json'):
            all_notes.append(os.path.join(root, file))

print(f"Total Clinical Notes: {len(all_notes)}")
print(f"Example path: {all_notes[0]}\n")

# 4. Ek note khol kar dekho
with open(all_notes[0], 'r') as f:
    sample_note = json.load(f)
    print("Sample Clinical Note Structure:")
    print(json.dumps(sample_note, indent=2)[:800])