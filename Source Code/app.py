from flask import Flask, request, render_template, send_from_directory,flash
from pylab import *
import os



app=Flask(__name__)
app.secret_key='random string'

#classes=['VeryMildDemented','NonDemented','MildDemented']
classes=['Alzheimers','Normal','Mild Cognitive Impairment']

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/upload")
def upload():
    return render_template("upload.html")
@app.route('/upload1/<filename>')
def send_image(filename):
    return send_from_directory("images", filename)

@app.route("/upload1", methods=["POST","GET"])
def upload1():
    if request.method=='POST':
        m = int(request.form['alg'])
        myfile = request.files['file']
        fn = myfile.filename
        mypath = os.path.join('images/', fn)
        myfile.save(mypath)
        # import tensorflow as tf
        import numpy as np
        from tensorflow.keras.preprocessing import image
        from tensorflow.keras.models import load_model
        if m == 1:
            new_model = load_model('visualizations/copyofcnnmodel9125.h5')
            test_image = image.load_img(mypath, target_size=(128,128))
            test_image = image.img_to_array(test_image)
            test_image=test_image/255
            test_image = image.img_to_array(test_image)

            test_image = np.expand_dims(test_image, axis=0)

        if m == 2:
            new_model = load_model('visualizations/copyofsvmmodel9621.h5')
            test_image = image.load_img(mypath, target_size=(128,128))
            test_image = image.img_to_array(test_image)
            test_image = test_image/255
            test_image = np.expand_dims(test_image, axis=0)

        else:
            new_model = load_model('visualizations/copyofmobilenet9811.h5')
            test_image = image.load_img(mypath, target_size=(224,224))
            test_image = image.img_to_array(test_image)
            test_image = test_image/255
            test_image = image.img_to_array(test_image)
            test_image = np.expand_dims(test_image, axis=0)



        print(test_image)


        result = new_model.predict(test_image)

        print(result)
        prediction = classes[np.argmax(result)]



    return render_template("template.html", image_name=fn,text=prediction)
    return render_template("upload.html")

if __name__=='__main__':
    app.run(debug=True)



