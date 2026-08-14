import os
import pandas as pd
import requests
from io import BytesIO
from PIL import Image
from tqdm import tqdm
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# Load CLIP model for image embeddings
print("Loading CLIP model...")
model = SentenceTransformer('clip-ViT-L-14')

print("Loading dataset...")
df = pd.read_csv('byrappa_tejas_31july.csv')
# drop na rows for image_url
df = df.dropna(subset=['image_url'])

# Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="clothing_images_v2",
    metadata={"hnsw:space": "cosine"}
)

print(f"Processing {len(df)} records...")

# Iterate through dataset and generate embeddings
for idx, row in tqdm(df.iterrows(), total=len(df)):
    sku = str(row['SKU'])
    
    # Check if this sku is already in the collection (to avoid re-downloading on re-run)
    existing = collection.get(ids=[sku])
    if existing and existing['ids'] and len(existing['ids']) > 0:
        continue

    img_url = row['image_url']
    try:
        response = requests.get(img_url, timeout=10)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
        
        # Generate hybrid embedding (image + text)
        image_embedding = model.encode(image)
        text_embedding = model.encode(str(row['Name']))
        
        # Average the two embeddings
        hybrid_embedding = ((image_embedding + text_embedding) / 2.0).tolist()
        
        # Add to ChromaDB
        metadata = {
            "name": str(row['Name']),
            "sku": sku,
            "retail_price": str(row['Retail Price']),
            "discounted_price": str(row['Discounted Price']),
            "image_url": str(row['image_url']),
            "website_link": str(row['Website Link'])
        }
        
        collection.add(
            embeddings=[hybrid_embedding],
            metadatas=[metadata],
            ids=[sku]
        )
    except Exception as e:
        print(f"Error processing SKU {sku} - {img_url}: {e}")

print("Indexing complete!")
