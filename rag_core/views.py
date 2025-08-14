from django.shortcuts import render, redirect
from .forms import ResearchPaperForm
from .models import ResearchPaper
from .utils import extract_text_from_pdf, chunk_text, embed_chunks, store_chunks_in_chroma, retrieve_relevant_chunks 
import os
import numpy as np
from django.http import HttpResponse

def upload_paper(request):
    if request.method == 'POST':
        form = ResearchPaperForm(request.POST, request.FILES)
        if form.is_valid():
            paper = form.save()
            pdf_path = os.path.join('media', str(paper.pdf_file))
            extracted_text = extract_text_from_pdf(pdf_path)

            # Chunk the text
            chunks = chunk_text(extracted_text, max_tokens=500)

            # Save chunks to a file (optional)
            chunk_path = os.path.join('media', f"{paper.title}_chunks.txt")
            with open(chunk_path, "w", encoding="utf-8") as f:
                for i, chunk in enumerate(chunks):
                    f.write(f"--- Chunk {i+1} ---\n{chunk}\n\n")

            # Embed the chunks
            embeddings = embed_chunks(chunks)

            # Save embeddings to a file (optional)
            embed_path = os.path.join('media', f"{paper.title}_embeddings.npy")
            np.save(embed_path, embeddings)

            store_chunks_in_chroma(chunks, paper.title)

            return redirect('upload_success')
    else:
        form = ResearchPaperForm()
    return render(request, 'upload.html', {'form': form})

def ask_question(request):
    query = request.GET.get("q")
    paper_title = request.GET.get("title")  # Or use a default/test title
    results = retrieve_relevant_chunks(query, paper_title)

    response_text = "\n\n".join([doc.page_content for doc in results])
    return HttpResponse(response_text)

def upload_success(request):
    return render(request, 'success.html')