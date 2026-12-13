from pypdf import PdfReader 
# with open("sample.txt") as file:
#     text = file.read()

reader = PdfReader("sample.pdf")
text = ""
for page in reader.pages:
    page_text = page.extract_text()
    text = text + page_text
    print(text)

words = text.split()
chunk_size = 7
overlap = 2

for word in range(0,len(words),chunk_size - overlap):
   chunk = words[word:word+5]
   print(chunk)