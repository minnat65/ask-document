from django.urls import path
from .views import TestView, ChatBotView, DocumentUploadView, GetPutDeleteDocumentView, ChatWithDocView

urlpatterns = [
    path('test/', TestView.as_view(), name='test'),
    path("chat/", ChatBotView.as_view(), name="chat-bot"),
    path("documents/", DocumentUploadView.as_view(), name="document"),
    path("documents/<int:document_id>", GetPutDeleteDocumentView.as_view(), name="document"),
    path("documents/chat/", ChatWithDocView.as_view(), name="chat-with-doc"),
]