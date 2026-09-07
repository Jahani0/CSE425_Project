from datasets import load_dataset

print("Loading MusicCaps dataset...")

dataset = load_dataset("google/MusicCaps", split="train")

print("\nDataset loaded successfully!")
print(dataset)

print("\nNumber of samples:", len(dataset))

print("\nColumns:")
print(dataset.column_names)

sample = dataset[0]

print("\n--- FIRST SAMPLE ---")

print("\nCaption:")
print(sample["caption"])

print("\nAspect list:")
print(sample["aspect_list"])

print("\nPython type of aspect_list:")
print(type(sample["aspect_list"]))
