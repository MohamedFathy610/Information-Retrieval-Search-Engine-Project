from sklearn.datasets import fetch_20newsgroups
import os
import random

# Technology categories
categories = [
    'comp.graphics',
    'comp.os.ms-windows.misc',
    'comp.sys.ibm.pc.hardware',
    'comp.sys.mac.hardware',
    'comp.windows.x',
    'sci.electronics',
    'sci.crypt'
]

print("Downloading Technology Dataset...")

dataset = fetch_20newsgroups(
    subset='all',
    categories=categories,
    remove=('headers', 'footers', 'quotes')
)

# Remove empty documents
documents = [
    doc.strip()
    for doc in dataset.data
    if doc.strip()
]

# Select exactly 3000 documents
random.seed(42)
selected_documents = random.sample(documents, 3000)

# Create output directory
output_folder = "documents"
os.makedirs(output_folder, exist_ok=True)

# Save documents
for i, document in enumerate(selected_documents, start=1):

    file_path = os.path.join(
        output_folder,
        f"document_{i}.txt"
    )

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(document)

print("================================")
print("Download Completed Successfully!")
print(f"Total Documents: {len(selected_documents)}")
print(f"Saved in: {output_folder}")
print("================================")
