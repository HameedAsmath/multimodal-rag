from langchain_text_splitters import RecursiveCharacterTextSplitter

FILE_PATH = "Data/sample.txt"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

with open(FILE_PATH, "r", encoding="utf-8") as file:
    full_text=file.read()

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

chunks = splitter.split_text(full_text)

print("Total chunks", len(chunks))
print("-" * 100)

for index, chunk in enumerate(chunks, start=1):
    print(f"Chunk {index}: {chunk}")
    print("-"*100)
