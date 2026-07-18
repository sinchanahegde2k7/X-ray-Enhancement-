import tensorflow as tf

model = tf.keras.models.load_model('xray_enhancement_model.keras')

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('xray_enhancement_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("Converted to TFLite successfully!")