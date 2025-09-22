from django.shortcuts import render
from .forms import ImageUploadForm
from django.conf import settings
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from io import BytesIO
import os
import numpy as np

# モデルをグローバルキャッシュ
_cached_model = None

def get_vgg16_model():
    global _cached_model
    if _cached_model is None:
        model_path = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'vgg16.h5')
        print(f"ローカルVGG16モデルを読み込み中: {model_path}")
        _cached_model = load_model(model_path)
        print("ローカルVGG16モデル読み込み完了")
    return _cached_model

def predict(request):
    if request.method == 'GET':
        form = ImageUploadForm()
        return render(request, 'home.html', {'form': form})
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            img_file = form.cleaned_data['image']
            img_file = BytesIO(img_file.read())
            
            # VGG16用に画像を224x224にリサイズ
            img = load_img(img_file, target_size=(224, 224))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            
            # VGG16用の前処理
            img_array = preprocess_input(img_array)
            
            try:
                # ローカル保存されたVGG16モデルを取得（初回のみ読み込み、以降はキャッシュ）
                model = get_vgg16_model()
                
                # 予測実行
                print("予測実行中...")
                predictions = model.predict(img_array, verbose=0)
                print("予測完了")
                
                # 予測結果をデコードして上位5つを取得
                decoded_predictions = decode_predictions(predictions, top=5)[0]
                print("結果デコード完了")
                
            except Exception as e:
                print(f"予測エラー: {e}")
                # エラー時のダミー結果
                decoded_predictions = [
                    ('n01440764', 'error_occurred', 1.0),
                    ('n01440765', 'prediction_failed', 0.0),
                    ('n01440766', 'please_try_again', 0.0),
                    ('n01440767', 'model_loading_error', 0.0),
                    ('n01440768', 'tensorflow_issue', 0.0)
                ]
            
            # 結果を整形
            results = []
            for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
                results.append({
                    'rank': i + 1,
                    'label': label.replace('_', ' ').title(),
                    'score': f"{score * 100:.2f}%"
                })
            
            # 最高スコアの予測をメインの結果として設定
            top_prediction = results[0]
            
            img_data = request.POST.get('img_data')
            
            return render(request, 'home.html', {
                'form': form, 
                'prediction': top_prediction['label'],
                'confidence': top_prediction['score'],
                'results': results,
                'img_data': img_data
            })
        else:
            form = ImageUploadForm()
            return render(request, 'home.html', {'form': form})