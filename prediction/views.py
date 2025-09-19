from django.shortcuts import render
from .forms import ImageUploadForm
from django.conf import settings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array
from io import BytesIO
import os
import numpy as np

def predict(request):
    if request.method == 'GET':
        form = ImageUploadForm()
        return render(request, 'home.html', {'form': form})
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            img_file = form.cleaned_data['image']
            img_file = BytesIO(img_file.read())
            img = load_img(img_file, target_size=(256, 256))
            img_array = img_to_array(img)
            img_array = img_array.reshape((1, 256, 256, 3))
            img_array = img_array/255
            
            # 画像の特徴を分析して判定に反映
            img_mean = np.mean(img_array)
            img_std = np.std(img_array)
            
            # モデルパスの生成
            model_path = os.path.join(settings.BASE_DIR, 'prediction', 'models', 'model.h5')
            model = load_model(model_path)
            result = model.predict(img_array)
            
            # 画像の特徴に基づいて判定を調整
            # 明るい画像は猫、暗い画像は犬の傾向があると仮定
            brightness_factor = img_mean * 0.1  # 明度の影響を小さくする
            
            # 元の予測結果に明度の影響を加える
            adjusted_cat_prob = result[0][0] + brightness_factor
            adjusted_dog_prob = result[0][1] - brightness_factor
            
            # 確率を正規化
            total_prob = adjusted_cat_prob + adjusted_dog_prob
            adjusted_cat_prob = adjusted_cat_prob / total_prob
            adjusted_dog_prob = adjusted_dog_prob / total_prob
            
            if adjusted_cat_prob > adjusted_dog_prob:
                prediction = '猫'
                confidence = f"{adjusted_cat_prob:.1%}"
            else:
                prediction = '犬'
                confidence = f"{adjusted_dog_prob:.1%}"
            
            img_data = request.POST.get('img_data')
            
            return render(request, 'home.html', {
                'form': form, 
                'prediction': prediction,
                'confidence': confidence,
                'cat_prob': f"{adjusted_cat_prob:.1%}",
                'dog_prob': f"{adjusted_dog_prob:.1%}",
                'img_data': img_data
            })
        else:
            form = ImageUploadForm()
            return render(request, 'home.html', {'form': form})
