from rest_framework.views import APIView
import traceback
import os
from rest_framework.response import Response
from rest_framework import status
from .serializers import DocumentSerializer
from .models import Document

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA
# from langchain.chat_models import ChatOpenAI
from langchain_community.chat_models import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document as LCDocument
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from langchain.chat_models import init_chat_model

from .utils.constant import system_message
from .utils.helper import vectorstore, PINECONE_INDEX_NAME, PINECONE_API_KEY

# pass model info
model = init_chat_model("gpt-4o-mini", model_provider="openai")

# system_message = "You are very helpfull bot, help user by repying to their query in best way possible."
message_list = []
message_list.append(SystemMessage(system_message))

initial_prompts_template = ChatPromptTemplate.from_messages(messages=message_list)

import fitz  # PyMuPDF

def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text()
    return text

def create_and_store_chunks(text: str, source_name: str, document_id: int):
    print("inside create_and_store_chunks")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)

    documents = []
    for i, chunk in enumerate(chunks):
        doc = LCDocument(
            page_content=chunk,
            metadata={
                "source": source_name,
                "page": i + 1,  # page approximation
                "document_id": str(document_id),  # store doc PK
                "chunk_id": f"{document_id}-{i}"  # unique ID per chunk
            }
        )
        documents.append(doc)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print("embeddings started")

    try:
        # The .from_documents() method handles:
        # a) Generating embeddings for each document.
        # b) Upserting (inserting/updating) the embeddings and metadata to Pinecone.
        # It also implicitly handles Pinecone initialization if not done explicitly.
        vectorstore = PineconeVectorStore.from_documents(
            documents,
            embeddings,
            index_name=PINECONE_INDEX_NAME,
            # namespace="optional_namespace" # Use namespaces to logically separate data within an index
                                             # e.g., for different users or document types
        )
        print(f"Successfully stored {len(documents)} chunks in Pinecone index '{PINECONE_INDEX_NAME}'.")
        # print("VectorStore instance:", vectorstore) # You can return this if you need to perform queries immediately
    except Exception as e:
        print(f"Error storing chunks in Pinecone: {e}")
        print("Please ensure your Pinecone API Key, Environment, and Index Name are correct.")
        print(f"Also, verify that the index '{PINECONE_INDEX_NAME}' exists in your Pinecone dashboard with dimension 384 and metric 'cosine'.")
        # For Pinecone free tier, there are limits on index size (2GB storage) and number of indexes (5 serverless).
        # Check your Pinecone dashboard for usage.

# Create your views here.
class TestView(APIView):
    def post(self, request):
        data = request.data  # This gets the posted JSON
        return Response({
            "message": "Received your data!",
            "your_data": data
        }, status=status.HTTP_200_OK)
    
class ChatBotView(APIView):
    def post(self, request):
        data = request.data  # This gets the posted JSON
        print("data", data)
        user_message = data["user_message"]

        # append user message with system message
        message_list.append(HumanMessage(user_message))

        # prepare prompt
        prompt_template = ChatPromptTemplate(messages=message_list)
        prompt = prompt_template.invoke({})

        res = model.invoke(prompt)
        print("res: ", res)

        return Response({
            "message": "Received your data!",
            "ai_message": res.content
        }, status=status.HTTP_200_OK)

class DocumentUploadView(APIView):
    def post(self, request, *args, **kwargs):
        serializer = DocumentSerializer(data=request.data)
        print("serializer", serializer)

        if serializer.is_valid():
            document = serializer.save()
            file_path = document.file.path
            try:
                extracted_text = extract_text_from_pdf(file_path)
                # print("extracted_text: ", extracted_text)
                create_and_store_chunks(extracted_text, document.name, document.id)
            except:
                traceback.print_exc()
                return Response({
                    "message": "File uploaded, but text extraction/embedding failed",
                }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            return Response({
                "message": "Document uploaded successfully",
                "data": serializer.data
            }, status=status.HTTP_201_CREATED)

        return Response({
            "message": "Upload failed",
            "errors": serializer.errors
        }, status=status.HTTP_400_BAD_REQUEST)
    
    def get(self, request):
        documents = Document.objects.all()

        serializer = DocumentSerializer(documents, many=True)

        return Response({
            "message": "Successfull",
            "data": serializer.data
        }, status=status.HTTP_200_OK)

class GetPutDeleteDocumentView(APIView):
    def get(self, request, document_id):
        if document_id == None:
            return Response({
                "message": "document_id is required."
            }, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            document = Document.objects.get(id=document_id)
        except:
            return Response({
                "message": "succesfull.",
                "data": {},
            }, status=status.HTTP_200_OK)

        serializer = DocumentSerializer(document)

        return Response({
            "message": "succesfull.",
            "data": serializer.data,
        }, status=status.HTTP_200_OK)
    
    def delete(self, request, document_id):
        if document_id == None:
            return Response({
                "message": "document_id is required."
            }, status=status.HTTP_400_BAD_REQUEST)
        document = Document.objects.get(id=document_id)

        pc = Pinecone(api_key=PINECONE_API_KEY)  # or env-based
        index = pc.Index(PINECONE_INDEX_NAME)

        # Delete vector embeddings from Pinecone
        # You can delete by namespace or by filtering
        # Option 1: Query vector IDs by metadata (needs metadata-based deletion)
        # Option 2: If you used predictable vector_ids like f"{document_id}-{i}"
        # prefix = f"{document_id}-"
        pinecone_index = pc.Index(PINECONE_INDEX_NAME)

        # Get all vector IDs with that prefix
        # NOTE: This assumes you have a way to get them — better to store vector_ids in DB
        # For now, we’ll do batch deletion:
        pinecone_index.delete(filter={"document_id": str(document_id)})
        print(f"Deleted vectors for document_id {document_id} from Pinecone index '{PINECONE_INDEX_NAME}'.")

        # Delete from DB
        document.delete()

        return Response({
            "message": "document deleted successfully."
        }, status=status.HTTP_204_NO_CONTENT)
    
class ChatWithDocView(APIView):
    def post(self, request):
        query = request.data.get("query")
        document_id = request.data.get("document_id")

        if not query:
            return Response({"error": "Missing 'query'"}, status=400)
        
        # Create Retriever
        retriever = vectorstore.as_retriever(
            search_type="similarity", 
            search_kwargs={
                "k": 2,
                "filter": {"document_id": str(document_id)}  # Optional: filter by document_id if needed
            }
        )
        # print("retriever: ", retriever)
        # Use OpenAI Chat LLM
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True  # Important for citation/reference
        )

        result = qa_chain({"query": query})
        # print("result: ", result)

        return Response({
            "answer": result["result"],
            "citations": [
                {
                    "text": doc.page_content,
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page", "N/A")
                } for doc in result["source_documents"]
            ]
        })