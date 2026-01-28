from tkinter import *
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog

import numpy as np 
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.utils import resample
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import os, joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout, MaxPooling1D
from tensorflow.keras.callbacks import History

global filename
global classifier
global X, y, X_train, X_test, y_train, y_test ,Predictions
global dataset, df, df2, sc
global le, labels

def upload():
    global filename
    global dataset, df
    filename = filedialog.askopenfilename(initialdir = "Datasets")
    text.delete('1.0', END)
    text.insert(END,filename+' Loaded\n\n')
    df= pd.read_csv(filename)
    text.insert(END,'\n\nPredicting AI_Job_Market_Insights Dataset: \n', str(df.head()))
    text.insert(END,df.head())

def preprocess():
    global dataset, df
    global X, y, X_train, X_test, y_train, y_test, sc, labels
    text.delete('1.0', END)

    # Display basic information about the dataset
    #text.insert(END, '\n\nInformation of the dataset: \n', str(df.info()))
    print(df.info())
    text.insert(END, '\n\nDescription of the dataset: \n' + str(df.describe().T))
    text.insert(END, '\n\nChecking null values in the dataset: \n' + str(df.isnull().sum()))

    le=LabelEncoder()
    df['Job_Title']=le.fit_transform(df['Job_Title'])
    df['Industry']=le.fit_transform(df['Industry'])
    df['Company_Size']=le.fit_transform(df['Company_Size'])
    df['Required_Skills']=le.fit_transform(df['Required_Skills'])
    df['Location']=le.fit_transform(df['Location'])
    df['AI_Adoption_Level']=le.fit_transform(df['AI_Adoption_Level'])
    df['Automation_Risk']=le.fit_transform(df['Automation_Risk'])
    df['Remote_Friendly']=le.fit_transform(df['Remote_Friendly'])
    df['Job_Growth_Projection']=le.fit_transform(df['Job_Growth_Projection'])
    
    category_order = ['Growth','Stable','Decline']
    plt.figure(figsize=(10, 6))
    ax = sns.countplot(data=df, x='Job_Growth_Projection')
    plt.xlabel('skill future predection')
    ax.set_xticklabels(category_order)
    plt.ylabel('Count')
    plt.title('Count of each type')
    for p in ax.patches:
        ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', fontsize=10, color='black', xytext=(0, 5),
                    textcoords='offset points')
    plt.show()

    x=df.iloc[:,:-1]
    y=df.iloc[:,-1]
    
    from sklearn.utils import resample
    X_oversampled, y_oversampled = resample(x, y, n_samples=1500, random_state=42)
    
    #from sklearn.preprocessing import PolynomialFeatures

    #poly = PolynomialFeatures(degree=2, include_bias=False)
    #X_poly = poly.fit_transform(x_smote)
    
    sns.set(style="darkgrid") 
    plt.figure(figsize=(12, 6)) 
    ax = sns.countplot(x=y_oversampled, data=df)
    plt.title("Count Plot")  
    plt.xlabel("Categories") 
    plt.ylabel("Count") 

    for p in ax.patches:
        ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', fontsize=10, color='black', xytext=(0, 5),
                    textcoords='offset points')

    plt.show()  
    labels = ['Growth','Stable','Decline']

    X_train, X_test, y_train, y_test = train_test_split(X_oversampled, y_oversampled, test_size=0.2, random_state=44)
    text.insert(END, "\n\nTotal Records used for training: " + str(len(X_train)) + "\n")
    text.insert(END, "\n\nTotal Records used for testing: " + str(len(X_test)) + "\n\n")
    
    print('X_train:', X_train)
    sc = StandardScaler()
    
    # Scaling the features
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    print('Scaled_X_train:', X_train)
    # Correlation heatmap
    plt.figure(figsize=(14, 14))
    sns.set(font_scale=1)
    sns.heatmap(df.corr(), cmap='GnBu_r', annot=True, square=True, linewidths=.5)
    plt.title('Variable Correlation')
    plt.show()

precision = []
recall = []
fscore = []
accuracy = []

def calculateMetrics(algorithm, testY,predict):
    global labels
    
    testY = testY.astype('int')
    predict = predict.astype('int')
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100 
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    print(algorithm+' Accuracy    : '+str(a))
    print(algorithm+' Precision   : '+str(p))
    print(algorithm+' Recall      : '+str(r))
    print(algorithm+' F1-SCORE      : '+str(f))
    text.insert(END, "Performance Metrics of " + str(algorithm) + "\n")
    text.insert(END, "Accuracy: " + str(a) + "\n")
    text.insert(END, "Precision: " + str(p) + "\n")
    text.insert(END, "Recall: " + str(r) + "\n")
    text.insert(END, "F1-SCORE: " + str(f) + "\n\n")
    report=classification_report(predict, testY,target_names=labels)
    print('\n',algorithm+" classification report\n",report)
    text.insert(END, "classification report: \n" + str(report) + "\n\n")
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(5, 5)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="Blues" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()
    
def GBClassifier():
    global GBC, X_train, X_test, y_train, y_test
    global predict

    model_folder = 'model'
    path = os.path.join(model_folder, 'GradientBoostingClassifier.pkl')
    if os.path.exists(path):
        #load the model:
        GBC=joblib.load(path)
        print('model loaded successfully')
        predict=GBC.predict(X_test)
        calculateMetrics("GradientBoostingClassifier",predict,y_test)
    else:
        #train the model:
        GBC=GradientBoostingClassifier()
        GBC.fit(X_train,y_train)
        #saving model:
        joblib.dump(GBC,path)
        print('model saved successfully')
        predict=GBC.predict(X_test)
        calculateMetrics("GradientBoostingClassifier",predict,y_test)
             
def build_CNN_Model(input_shape, num_classes=3):
    model = Sequential()
    model.add(Conv1D(filters=32, kernel_size=2, activation='relu', input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(Conv1D(filters=64, kernel_size=2, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def extract_cnn_features(model, X_input):
    # Debug: Print layer structure
    for idx, layer in enumerate(model.layers):
        print(f"Layer {idx}: {layer.name} - Output Shape: {layer.output_shape}")

    # Select the correct layer (adjust index as needed)
    selected_layer_index = -2  # Start with the second-to-last layer
    while isinstance(model.layers[selected_layer_index], Dropout):  # Skip Dropout layers
        selected_layer_index -= 1

    # Build the feature extractor
    feature_extractor = Model(inputs=model.input, outputs=model.layers[selected_layer_index].output)
    
    # Extract features
    features = feature_extractor.predict(X_input)
    return features


def CNNClassifierModel():
    global X_train, X_test, y_train, y_test
    global cnn_model,RFC_model,extract_cnn_features, predict

    input_shape = (X_train.shape[1], 1)

    # One-hot encode the target labels
    y_train_onehot = tf.keras.utils.to_categorical(y_train, num_classes=3)
    y_test_onehot = tf.keras.utils.to_categorical(y_test, num_classes=3)

    if os.path.exists('Model/CNNClassifier.h5'):
        cnn_model = tf.keras.models.load_model('Model/CNNClassifier.h5')
        history_loaded = joblib.load('Model/CNN_TrainingHistory.pkl')

        print("CNN Model loaded successfully.")
        
        # Extract features from CNN for training RFC
        X_train_features = extract_cnn_features(cnn_model, X_train.reshape(-1, X_train.shape[1], 1))
        X_test_features = extract_cnn_features(cnn_model, X_test.reshape(-1, X_test.shape[1], 1))

        # Train the RFC model on the CNN features
        RFC_model = RandomForestClassifier(n_estimators=200, random_state=42)
        RFC_model.fit(X_train_features, y_train)
        
        # Save the RFC model
        joblib.dump(RFC_model, 'Model/RFClassifier.pkl')

        # Predict and calculate metrics
        predict = RFC_model.predict(X_test_features)
        calculateMetrics("CNN Classifier", predict, y_test)
        
        plot_history(history_loaded)

    else:
        # If CNN model is not trained, train it
        cnn_model = build_CNN_Model(input_shape, num_classes=3)
        history = cnn_model.fit(X_train.reshape(-1, X_train.shape[1], 1), y_train_onehot, epochs=10, batch_size=32, validation_data=(X_test.reshape(-1, X_test.shape[1], 1), y_test_onehot))
        
        # Save the CNN model
        cnn_model.save('Model/CNNClassifier.h5')

        # Save the history of training for plotting
        joblib.dump(history.history, 'Model/CNN_TrainingHistory.pkl')

        # Extract features from CNN for training RFC
        X_train_features = extract_cnn_features(cnn_model, X_train.reshape(-1, X_train.shape[1], 1))
        X_test_features = extract_cnn_features(cnn_model, X_test.reshape(-1, X_test.shape[1], 1))

        # Train the RFC model on the CNN features
        RFC_model = RandomForestClassifier(n_estimators=200, random_state=42)
        RFC_model.fit(X_train_features, y_train)

        # Save the RFC model
        joblib.dump(RFC_model, 'Model/RFClassifier.pkl')

        # Predict and calculate metrics
        predict = RFC_model.predict(X_test_features)
        calculateMetrics("CNN Classifier", predict, y_test)

        # Plot training history
        plot_history(history.history)


def plot_history(history):
    # Access the history dictionary
    history_dict = history#.history

    # Check if 'accuracy' or 'acc' exists
    accuracy_key = 'accuracy' if 'accuracy' in history_dict else 'acc'
    val_accuracy_key = 'val_accuracy' if 'val_accuracy' in history_dict else 'val_acc'

    # Plot accuracy
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history_dict[accuracy_key], label='train accuracy')
    plt.plot(history_dict[val_accuracy_key], label='validation accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Model Accuracy')

    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history_dict['loss'], label='train loss')
    plt.plot(history_dict['val_loss'], label='validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Model Loss')

    plt.show()
       
def predict():
    global sc, cnn_model,RFC_model,extract_cnn_features
    #text.delete('1.0', END)
    file = filedialog.askopenfilename(initialdir="Datasets")
    test = pd.read_csv(file)
    print(test)
    le=LabelEncoder()
    test['Job_Title']=le.fit_transform(test['Job_Title'])
    test['Industry']=le.fit_transform(test['Industry'])
    test['Company_Size']=le.fit_transform(test['Company_Size'])
    test['Required_Skills']=le.fit_transform(test['Required_Skills'])
    test['Location']=le.fit_transform(test['Location'])
    test['AI_Adoption_Level']=le.fit_transform(test['AI_Adoption_Level'])
    test['Automation_Risk']=le.fit_transform(test['Automation_Risk'])
    test['Remote_Friendly']=le.fit_transform(test['Remote_Friendly'])
    
    text.delete('1.0', END)
    text.insert(END, f'{filename} Loaded\n')
    text.insert(END, "\n\nloaded test data: \n" + str(test) + "\n")

    print('test',test)
    test2 = sc.transform(test)
    test2_features = extract_cnn_features(cnn_model, test2.reshape(-1, test2.shape[1], 1))
    predict = RFC_model.predict(test2_features)
    
    test['predicted skill'] = [labels[p] for p in predict]
    text.insert(END, "\n\nModel Predicted category in test data: \n" + str(test) + "\n")
    
def graph():
    columns = ["Algorithm Name", "Accuracy", "Precision", "Recall", "f1-score"]
    algorithm_names = ["GBClassifier", "CNN Classifier"]
    
    
    values = []
    for i in range(len(algorithm_names)):
        values.append([algorithm_names[i], accuracy[i], precision[i], recall[i], fscore[i]])
    
    temp = pd.DataFrame(values, columns=columns)
    text.delete('1.0', END)
    # Insert the DataFrame in the text console
    text.insert(END, "All Model Performance metrics:\n")
    text.insert(END, str(temp) + "\n")
    
    # Plotting the performance metrics
    metrics = ["Accuracy", "Precision", "Recall", "f1-score"]
    index = np.arange(len(algorithm_names))  # Positions of the bars

    # Set up the figure and axes
    fig, ax = plt.subplots(figsize=(10, 6))
    bar_width = 0.2  # Width of the bars
    opacity = 0.8

    # Plotting each metric with an offset
    plt.bar(index, accuracy, bar_width, alpha=opacity, color='b', label='Accuracy')
    plt.bar(index + bar_width, precision, bar_width, alpha=opacity, color='g', label='Precision')
    plt.bar(index + 2 * bar_width, recall, bar_width, alpha=opacity, color='r', label='Recall')
    plt.bar(index + 3 * bar_width, fscore, bar_width, alpha=opacity, color='y', label='f1-score')

    # Labeling the chart
    plt.xlabel('Algorithm')
    plt.ylabel('Scores')
    plt.title('Performance Comparison of All Models')
    plt.xticks(index + bar_width, algorithm_names)  # Setting the labels for x-axis (algorithms)
    plt.legend()

    # Display the plot
    plt.tight_layout()
    plt.show()



def close():
  main.destroy()

from tkinter import *
main = Tk()
main.title("Future Demand for Skills Predictor")
main.geometry("1000x850")
main.config(bg='light slate gray')  # Background color set to light green

# Title Label
font = ('Times New Roman', 15, 'bold')  # Changed font to Times New Roman
title = Label(main, text='AI-Powered Job Market Insights to Predict Future Demand for Skills Across Various Job Markets', 
              justify=CENTER, bg='darkgreen', fg='white')  # Updated colors for title
title.config(font=font, height=2, width=100)
title.pack(pady=10)

# Frame for Buttons (organized at the top)
button_frame = Frame(main, bg='slate gray')
button_frame.pack(pady=20)

# Button Font and Style
font1 = ('Times New Roman', 12, 'bold')  # Changed button font to Times New Roman

# Helper function to create buttons with different colors in a grid layout
def create_button(text, command, row, col, color):
    Button(button_frame, text=text, command=command, bg=color, fg='white', 
           activebackground='darkgreen', font=font1, width=25).grid(row=row, column=col, padx=15, pady=15)

# First row of buttons with different shades
create_button("Upload Job Dataset", upload, 0, 0, 'darkolivegreen')
create_button("Data Analysis and Preprocessing", preprocess, 0, 1, 'darkolivegreen')
create_button("GBClassifier Model", GBClassifier, 0, 2, 'darkolivegreen')

# Second row of buttons with different shades
create_button("CNN Classifier Model", CNNClassifierModel, 1, 0, 'darkolivegreen')
create_button("Performance Metrics Graph", graph, 1, 1, 'darkolivegreen')

# Third row of buttons with contrasting color
create_button("Prediction on Test Data", predict, 1, 2, 'darkolivegreen')
create_button("Close Application", close, 2, 1, 'darkolivegreen')


text_frame = Frame(main, bg='lightgreen')
text_frame.pack(pady=20)  # Padding for spacing

# Updated Text Box and Scrollbar appearance
text = Text(text_frame, height=25, width=125, wrap=WORD, bg='white', fg='black', font=('Times New Roman', 12))  # Changed font to Times New Roman
scroll = Scrollbar(text_frame, command=text.yview)
text.configure(yscrollcommand=scroll.set)

text.pack(side=LEFT, fill=BOTH, expand=True)
scroll.pack(side=RIGHT, fill=Y)

# Run the main loop
main.mainloop()