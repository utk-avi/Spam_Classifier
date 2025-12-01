import collections
import numpy as np
import svm 
import util

def get_words(message):
    return message.lower().split()

def create_dictionary(messages):

    words = [word for message in messages for word in get_words(message)]

    word_counts = collections.Counter(words)

    freq_words = [word for word, count in word_counts.items() if count>=5 ]

    return {word : index for index, word in enumerate(freq_words)}

def transform_text(messages, word_dictionary): 
    m, n = len(messages), len(word_dictionary)
    word_counts = [collections.Counter(get_words(message)) for message in messages]

    matrix = np.zeros((m,n), dtype = int)

    for i in range(m):
        for word, count in word_counts[i].items():
            if word in word_dictionary:
                matrix[i][word_dictionary[word]] += count
    return matrix

def fit_naive_bayes(matrix, label):
    _, n = matrix.shape

    phi_y = np.mean(label)

    phi_y1 = (1 + matrix[label == 1].sum(axis = 0))/(n + matrix[label == 1].sum())

    phi_y0 = ( 1 + matrix[label == 0].sum(axis = 0))/(n + matrix[label == 0].sum())

    return phi_y, phi_y1, phi_y0

def predict_naive_bayes(model, matrix):
    phi_y, phi_y1, phi_y0 = model

    return matrix@(np.log(phi_y1) - np.log(phi_y0)) + np.log(phi_y/(1 - phi_y)) >= 0

def compute_best_svm_radius(train_matrix, train_labels, val_matrix, val_labels, radius_list):

    best_radius = radius_list[0]

    best_accuracy = 0.0

    for radius in radius_list:
        accuracy = np.mean(svm.train_and_predict_svm(train_matrix, train_labels, val_matrix, radius) == val_labels)

        if accuracy > best_accuracy :
            best_radius = radius
            best_accuracy = accuracy
    
    return best_radius

train_messages, train_labels = util.load_spam_dataset('Data/ds6_train.tsv')
val_messages, val_labels = util.load_spam_dataset('Data/ds6_val.tsv')
test_messages, test_labels = util.load_spam_dataset('Data/ds6_test.tsv')

dictionary = create_dictionary(train_messages)


train_matrix = transform_text(train_messages, dictionary)

val_matrix = transform_text(val_messages, dictionary)
test_matrix = transform_text(test_messages, dictionary)

naive_bayes_model = fit_naive_bayes(train_matrix, train_labels)

naive_bayes_predictions = predict_naive_bayes(naive_bayes_model, test_matrix)

naive_bayes_accuracy = np.mean(naive_bayes_predictions == test_labels)

print('Naive Bayes had an accuracy of {} on the testing set'.format(naive_bayes_accuracy))

optimal_radius = compute_best_svm_radius(train_matrix, train_labels, val_matrix, val_labels, [0.01, 0.1, 1, 10])

print('The optimal SVM radius was {}'.format(optimal_radius))

svm_predictions = svm.train_and_predict_svm(train_matrix, train_labels, test_matrix, optimal_radius)

svm_accuracy = np.mean(svm_predictions == test_labels)

print('The SVM model had an accuracy of {} on the testing set'.format(svm_accuracy, optimal_radius))


