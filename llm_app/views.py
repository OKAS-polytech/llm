from django.shortcuts import render
from django.http import JsonResponse
from .llm_core.model import MiniLLM
import os
from django.conf import settings

# Global LLM instance (for simplicity in this mini app)
# In a real app, you'd handle this more robustly
model_path = os.path.join(settings.BASE_DIR, 'model_data.json')
llm = MiniLLM()
if os.path.exists(model_path):
    llm.load(model_path)

def index(request):
    return render(request, 'llm_app/index.html')

def train(request):
    if request.method == 'POST':
        text = request.POST.get('text', '')
        iterations = int(request.POST.get('iterations', 1))
        if text:
            llm.train(text, iterations=iterations)
            llm.save(model_path)
            return JsonResponse({'status': 'success', 'message': f'{iterations}回の学習が完了しました。'})
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)

def chat(request):
    if request.method == 'POST':
        prompt = request.POST.get('prompt', '')
        history = request.POST.get('history', '')

        # Format for conversation-aware generation
        # We append "AI：" to the end of the prompt to encourage the model to reply as the AI
        full_prompt = f"{history}ユーザー：{prompt}\nAI："

        response = llm.generate(full_prompt)
        return JsonResponse({'status': 'success', 'response': response})
    return JsonResponse({'status': 'error', 'message': 'Invalid request'}, status=400)
