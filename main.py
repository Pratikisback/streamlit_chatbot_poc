import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# We are using Faiss for creating the vector database and storing the vectors in it


def get_pdf_text(pdf_documents):
    text = ""
    for pdf in pdf_documents:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text(0)
    return text

def get_text_chunks(text):
    text_splitter      = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200, length_function=len)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    # embeddings = OpenAIEmbeddings()
    embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")
    vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)

    return vector_store

def main():
    load_dotenv()

    st.set_page_config(page_title="Ask you questions here", page_icon="We will decide it later")
    st.header("Ask you questions here")
    st.text_input("Your question goes here...")

    with st.sidebar:
        st.subheader("Upload docs in this tab")
        pdf_documents = st.file_uploader("Click here to upload doc file and click on 'Process'", accept_multiple_files=True)
        if st.button("Process"):
            with st.spinner("work in progress"):

                # get the pdf here to get the tokenised words
                raw_text = get_pdf_text(pdf_documents)
                
                # get the chunks out of them, with a certain amount of chunk overlap to prevent the incorrect sentence.
                text_chunks = get_text_chunks(raw_text)


                # create a vector store 
                vector_store = get_vector_store(text_chunks)


                st.write(text_chunks)
if __name__ == "__main__":
    main()