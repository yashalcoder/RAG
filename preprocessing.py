# preprocessing.py
import json
import os
import re
from typing import List, Dict
import pandas as pd
from collections import Counter

class ClinicalDataPreprocessor:
    """
    Comprehensive preprocessing for DiReCT dataset
    """
    
    def __init__(self, samples_path="data/samples"):
        self.samples_path = samples_path
        self.section_map = {
            "input1": "Chief Complaint",
            "input2": "History of Present Illness",
            "input3": "Past Medical History",
            "input4": "Family History",
            "input5": "Physical Exam",
            "input6": "Pertinent Results"
        }
        self.stats = {
            'total_files': 0,
            'filtered_out': 0,
            'missing_sections': {},
            'avg_length': 0
        }
    
    def load_raw_data(self) -> List[Dict]:
        """
        Step 1: Load all JSON files
        """
        print("📂 Step 1: Loading raw data...")
        raw_data = []
        
        for root, dirs, files in os.walk(self.samples_path):
            for file in files:
                if not file.endswith('.json'):
                    continue
                
                self.stats['total_files'] += 1
                filepath = os.path.join(root, file)
                
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # Extract path info
                    path_parts = filepath.split(os.sep)
                    disease_category = path_parts[-3] if len(path_parts) >= 4 else "Unknown"
                    pdd_category = path_parts[-2] if len(path_parts) >= 3 else "Unknown"
                    
                    raw_data.append({
                        'filepath': filepath,
                        'filename': file,
                        'disease_category': disease_category,
                        'pdd_category': pdd_category,
                        'raw_data': data
                    })
                    
                except Exception as e:
                    print(f"  ⚠️  Error loading {file}: {e}")
                    self.stats['filtered_out'] += 1
        
        print(f"  ✅ Loaded {len(raw_data)} files")
        return raw_data
    
    def extract_sections(self, raw_data: List[Dict]) -> List[Dict]:
        """
        Step 2: Extract and validate clinical note sections
        """
        print("\n📋 Step 2: Extracting clinical note sections...")
        processed_data = []
        
        for item in raw_data:
            data = item['raw_data']
            sections = {}
            missing_count = 0
            
            # Extract each section
            for key, section_name in self.section_map.items():
                value = data.get(key, "")
                
                # Clean the value
                if value:
                    value = str(value).replace("\ufeff", "").strip()
                    value = value.replace("None", "").strip()
                
                # Track missing sections
                if not value or value == "":
                    missing_count += 1
                    section_key = f"missing_{section_name}"
                    self.stats['missing_sections'][section_key] = \
                        self.stats['missing_sections'].get(section_key, 0) + 1
                    value = ""  # Set empty string for missing
                
                sections[key] = {
                    'name': section_name,
                    'content': value,
                    'is_missing': not bool(value)
                }
            
            # Add to processed data
            processed_data.append({
                **item,
                'sections': sections,
                'missing_sections_count': missing_count
            })
        
        print(f"  ✅ Extracted sections from {len(processed_data)} documents")
        return processed_data
    
    def filter_records(self, data: List[Dict], 
                       max_missing_sections: int = 3) -> List[Dict]:
        """
        Step 3: Filter out low-quality records
        """
        print(f"\n🔍 Step 3: Filtering records (max {max_missing_sections} missing sections)...")
        
        filtered_data = []
        for item in data:
            # Filter criteria
            if item['missing_sections_count'] <= max_missing_sections:
                filtered_data.append(item)
            else:
                self.stats['filtered_out'] += 1
        
        print(f"  ✅ Kept {len(filtered_data)} documents")
        print(f"  ❌ Filtered out {self.stats['filtered_out']} documents")
        return filtered_data
    
    def clean_text(self, text: str) -> str:
        """
        Step 4: Clean individual text
        """
        if not text:
            return ""
        
        # Remove special characters
        text = text.replace("\ufeff", "")
        text = text.replace("\n\n\n", "\n\n")
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove [**...**] placeholders (common in MIMIC)
        text = re.sub(r'\[\*\*.*?\*\*\]', '', text)
        
        # Remove dates/times patterns (for privacy)
        text = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4}', '[DATE]', text)
        text = re.sub(r'\d{1,2}:\d{2}', '[TIME]', text)
        
        # Remove numbers that might be IDs
        text = re.sub(r'\b\d{5,}\b', '[ID]', text)
        
        return text.strip()
    
    def tokenize_text(self, text: str) -> List[str]:
        """
        Step 5: Simple tokenization
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation except medical relevant ones
        text = re.sub(r'[^\w\s\-\./]', ' ', text)
        
        # Split into tokens
        tokens = text.split()
        
        # Remove very short tokens
        tokens = [t for t in tokens if len(t) > 1]
        
        return tokens
    
    def apply_preprocessing(self, data: List[Dict]) -> List[Dict]:
        """
        Step 6: Apply text cleaning and tokenization
        """
        print("\n🧹 Step 4: Cleaning and tokenizing text...")
        
        processed_documents = []
        total_length = 0
        
        for item in data:
            # Combine all sections into full text
            full_text_parts = []
            section_texts = {}
            all_tokens = []
            
            for key, section in item['sections'].items():
                if section['content']:
                    # Clean text
                    cleaned = self.clean_text(section['content'])
                    
                    # Tokenize
                    tokens = self.tokenize_text(cleaned)
                    
                    # Store
                    section_texts[key] = {
                        'name': section['name'],
                        'cleaned_text': cleaned,
                        'tokens': tokens,
                        'token_count': len(tokens)
                    }
                    
                    full_text_parts.append(f"{section['name']}:\n{cleaned}")
                    all_tokens.extend(tokens)
            
            # Combine full document
            full_text = "\n\n".join(full_text_parts)
            total_length += len(all_tokens)
            
            processed_documents.append({
                'document_id': item['filename'].replace('.json', ''),
                'filepath': item['filepath'],
                'disease_category': item['disease_category'],
                'pdd_category': item['pdd_category'],
                'sections': section_texts,
                'full_text': full_text,
                'all_tokens': all_tokens,
                'token_count': len(all_tokens),
                'metadata': {
                    'filename': item['filename'],
                    'disease_category': item['disease_category'],
                    'pdd_category': item['pdd_category'],
                    'missing_sections': item['missing_sections_count']
                }
            })
        
        self.stats['avg_length'] = total_length / len(processed_documents) if processed_documents else 0
        
        print(f"  ✅ Processed {len(processed_documents)} documents")
        print(f"  📊 Average token count: {self.stats['avg_length']:.0f}")
        return processed_documents
    
    def generate_statistics(self, documents: List[Dict]) -> Dict:
        """
        Step 7: Generate preprocessing statistics
        """
        print("\n📊 Step 5: Generating statistics...")
        
        # Disease category distribution
        disease_dist = Counter([d['disease_category'] for d in documents])
        
        # Token length distribution
        token_counts = [d['token_count'] for d in documents]
        
        # Section availability
        section_availability = {name: 0 for name in self.section_map.values()}
        for doc in documents:
            for section in doc['sections'].values():
                if section['cleaned_text']:
                    section_availability[section['name']] += 1
        
        stats = {
            'total_documents': len(documents),
            'disease_categories': len(disease_dist),
            'disease_distribution': dict(disease_dist),
            'token_stats': {
                'min': min(token_counts) if token_counts else 0,
                'max': max(token_counts) if token_counts else 0,
                'avg': sum(token_counts) / len(token_counts) if token_counts else 0
            },
            'section_availability': section_availability,
            'missing_sections_stats': self.stats['missing_sections']
        }
        
        return stats
    
    def save_processed_data(self, documents: List[Dict], 
                           output_file: str = "preprocessed_data.json"):
        """
        Step 8: Save preprocessed data
        """
        print(f"\n💾 Step 6: Saving preprocessed data to {output_file}...")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        
        print(f"  ✅ Saved {len(documents)} documents")
    
    def print_statistics(self, stats: Dict):
        """
        Print detailed statistics
        """
        print("\n" + "="*70)
        print("📊 PREPROCESSING STATISTICS")
        print("="*70)
        
        print(f"\n📄 Document Statistics:")
        print(f"  Total documents: {stats['total_documents']}")
        print(f"  Disease categories: {stats['disease_categories']}")
        
        print(f"\n📏 Token Statistics:")
        print(f"  Minimum tokens: {stats['token_stats']['min']}")
        print(f"  Maximum tokens: {stats['token_stats']['max']}")
        print(f"  Average tokens: {stats['token_stats']['avg']:.0f}")
        
        print(f"\n🏥 Disease Distribution:")
        for disease, count in sorted(stats['disease_distribution'].items()):
            print(f"  {disease}: {count} documents")
        
        print(f"\n📋 Section Availability:")
        for section, count in stats['section_availability'].items():
            percentage = (count / stats['total_documents']) * 100
            print(f"  {section}: {count}/{stats['total_documents']} ({percentage:.1f}%)")
        
        if stats['missing_sections_stats']:
            print(f"\n⚠️  Missing Sections Summary:")
            for section, count in stats['missing_sections_stats'].items():
                print(f"  {section}: {count} times")
        
        print("="*70)
    
    def run_full_pipeline(self) -> List[Dict]:
        """
        Run complete preprocessing pipeline
        """
        print("="*70)
        print("🚀 STARTING PREPROCESSING PIPELINE")
        print("="*70)
        
        # Step 1: Load
        raw_data = self.load_raw_data()
        
        # Step 2: Extract sections
        with_sections = self.extract_sections(raw_data)
        
        # Step 3: Filter
        filtered = self.filter_records(with_sections, max_missing_sections=3)
        
        # Step 4: Clean & tokenize
        processed = self.apply_preprocessing(filtered)
        
        # Step 5: Generate stats
        stats = self.generate_statistics(processed)
        
        # Step 6: Save
        self.save_processed_data(processed)
        
        # Print stats
        self.print_statistics(stats)
        
        print("\n✅ PREPROCESSING COMPLETE!")
        print("="*70)
        
        return processed


# Run preprocessing
if __name__ == "__main__":
    preprocessor = ClinicalDataPreprocessor(samples_path="data/samples")
    processed_documents = preprocessor.run_full_pipeline()
    
    print(f"\n💾 Output saved to: preprocessed_data.json")
    print(f"📊 Total processed documents: {len(processed_documents)}")