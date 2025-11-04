from flask import Flask, render_template, request
import pandas as pd
import pickle

import numpy as np


app = Flask(__name__)
data=pd.read_csv('Cleaned_data.csv')


# Load your trained model
model = pickle.load(open('SVCModel.pkl', 'rb'))



@app.route('/')
def home():
     marraiges = sorted(data['Marital_Status'].unique())
     

     return render_template('index.html',  marraiges= marraiges)
    
    


       
@app.route('/predict', methods=['POST'])
def predict():
    try:
       Age = request.form.get('Age')
       Gender = request.form.get('Gender')
       marraige = request.form.get('marraige')
       Fatigue = float(request.form.get('Fatigue'))
       Slowing = float(request.form.get('Slowing'))
       Pain = float(request.form.get('Pain'))
       Hygiene =float(request.form.get('Hygiene'))
       Movement = float(request.form.get('Movement'))
       
       
       
       
       
       

       

       

       features = pd.DataFrame([[Age,
             Gender,marraige, Fatigue, Slowing, Pain,
            Hygiene,Movement
            ]], columns=[
            'Age','Gender', 'Marital_Status', 'Fatigue', 'Slowing', 'Pain',
            'Hygiene', 'Movement'])  

       
   

           

      

        # ✅ Do NOT encode manually
       
        # ✅ Let model pipeline handle encoding
       prediction = model.predict(features)[0]

        # Convert prediction to readable result
       if prediction == 0:
            result = "No Schizophrenia"
      
       else:
            result = "Yes.Schizophrenia patient"

       return render_template('index.html', prediction=result)

    except Exception as e:
        raise e

       
       

















       


if __name__ == '__main__':
    app.run(debug=True)
