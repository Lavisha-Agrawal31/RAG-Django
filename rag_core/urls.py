from django.urls import path
from . import views

urlpatterns = [
    path('upload/', views.upload_paper, name='upload'),
    path('success/', views.upload_success, name='upload_success'),
    path('ask_question', views.ask_question, name='ask_question'),
]