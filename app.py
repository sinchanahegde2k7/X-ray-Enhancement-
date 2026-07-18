from flask import Flask, render_template, request
import numpy as np
from PIL import Image
import tensorflow as tf
import os

app = Flask(__name__)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='xray_enhancement_model.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

IMG_SIZE = 256

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/enhance', methods=['POST'])
def enhance():
    file = request.files['file']
    input_path = os.path.join('static/uploads', file.filename)
    file.save(input_path)

    # Preprocess (same as before)
    img = Image.open(input_path).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=(0, -1))

    # Run through TFLite interpreter instead of model.predict()
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    output_img = (output.reshape(IMG_SIZE, IMG_SIZE) * 255).astype(np.uint8)

    output_path = os.path.join('static/uploads', 'enhanced_' + file.filename)
    Image.fromarray(output_img).save(output_path)

    return render_template('index.html', input_image=input_path, output_image=output_path)

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)