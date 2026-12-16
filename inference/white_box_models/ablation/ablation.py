import sys
import pandas as pd
import numpy as np
from time import time
import json
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFECV, VarianceThreshold, SelectPercentile, f_classif
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from joblib import parallel_backend
import pickle
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.base import clone
import argparse
import csv

reading_easiness = ['flesch_kincaid_easiness', 'flesch_grade', 'dale_chall', 'ari', 'gf']

dictionary_feats = ['discourse_markers_ratio', 'abbreviations_ratio', 'positive_ratio', 'negative_ratio',
                    'profanity_ratio', 'interjections_ratio']

char_features = ['total_numbers_of_chars', 'avg_chars_per_document', 'upper_ratio', 'lower_ratio', 'ratio_of_periods', 'ratio_of_commas', 'ratio_of_semicolons',
                 'ratio_of_exclamation', 'ratio_of_parentheses',
                 'ratio_of_numbers', 'ratio_of_hyphens', 'ratio_of_colons', 'ratio_of_quotation_marks',
                 'spelling_errors']

sentence_feats = ['mean_n_of_words_per_sent', 'std_words_per_sentence', 'diff_between_min_and_max_sent']

word_features = ['average_word_length', 'maximum_word_length', 'minimum_word_length', 'std_w_length', 'ttr', 'cttr',
                 'mean_number_of_chars_per_word', 'words_with_two_chars_ratio', 'words_with_three_chars_ratio',
                 'standard_deviation_of_word_length', 'diff_longest_and_shortest_word', 'ratio_stopwords',
                 'ratio_acronyms',
                 'ratio_first_person_pronouns']

syn_features = ['mean_ramification_factor', 'mean_tree_width', 'mean_tree_depth', 'std_ramification_factor',
                'std_tree_width', 'std_tree_depth', 'percentage_of_modifiers',
                'freq_adv_dep', 'ratio_of_freq_mod_verbs', 'freq_comparative_and_superlative_adjectives_and_adverbs',
                'percentage_verbs_in_complex_tenses', 'present_ratio',
                'past_ratio', 'ner_ratio',

                '.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'AFX', 'CC',
                'CD', 'DT', 'EX', 'FW', 'HYPH', 'IN', 'JJ', 'JJR',
                'JJS', 'LS', 'MD', 'NIL', 'NN', 'NNP', 'NNPS', 'NNS', 'PDT', 'POS', 'PRP', 'PRP$', 'RB', 'RBR', 'RBS',
                'RP', 'TO', 'UH', 'VB', 'VBD',
                'VBG', 'VBN', 'VBP', 'VBZ', 'WDT', 'WP', 'WP$', 'WRB', 'SP', 'ADD', 'NFP', 'GW', 'XX', 'BES', 'HVS',
                '_SP', 'PUNCT', 'BRACKETS', 'QUOTATION',
                'SYMBOL', 'ADJECTIVE', 'COMMON_NOUN', 'PROPER_NOUN', 'ADVERB', 'VERB', 'WH', 'DETERMINER', 'PRONOUN',
                'CONJUNCTION_ADPOSITION', 'SPACE', 'AUX_SPECIAL',

                'ROOT', 'acl', 'acomp', 'advcl', 'advmod', 'agent', 'amod', 'appos', 'attr', 'aux', 'auxpass', 'case',
                'cc',
                'ccomp', 'compound', 'conj', 'csubj', 'csubjpass', 'dative', 'dep', 'det', 'dobj', 'expl', 'intj',
                'mark',
                'meta', 'neg', 'nmod', 'npadvmod', 'nsubj', 'nsubjpass', 'nummod', 'oprd', 'parataxis', 'pcomp', 'pobj',
                'poss', 'preconj', 'predet', 'prep', 'prt', 'punct', 'quantmod', 'relcl', 'xcomp']

syntactic_tree_features = ['mean_ramification_factor', 'mean_tree_width', 'mean_tree_depth', 'std_ramification_factor',
                'std_tree_width', 'std_tree_depth']

syntactic_ratio_features = [ 'percentage_of_modifiers',
                'freq_adv_dep', 'ratio_of_freq_mod_verbs', 'freq_comparative_and_superlative_adjectives_and_adverbs',
                'percentage_verbs_in_complex_tenses', 'present_ratio',
                'past_ratio', 'ner_ratio']

syntactic_ratio_features_no_adv = [ 'percentage_of_modifiers',
                'freq_adv_dep', 'ratio_of_freq_mod_verbs',
                'percentage_verbs_in_complex_tenses', 'present_ratio',
                'past_ratio', 'ner_ratio']


syntactic_ratio_feats_with_tree = ['mean_ramification_factor', 'mean_tree_width', 'mean_tree_depth', 'std_ramification_factor',
                'std_tree_width', 'std_tree_depth', 'percentage_of_modifiers',
                'freq_adv_dep', 'ratio_of_freq_mod_verbs', 'freq_comparative_and_superlative_adjectives_and_adverbs',
                'percentage_verbs_in_complex_tenses', 'present_ratio',
                'past_ratio', 'ner_ratio']


syntactic_ratio_feats_with_tree_no_adv = ['mean_ramification_factor', 'mean_tree_width', 'mean_tree_depth', 'std_ramification_factor',
                'std_tree_width', 'std_tree_depth', 'percentage_of_modifiers',
                'freq_adv_dep', 'ratio_of_freq_mod_verbs',
                'percentage_verbs_in_complex_tenses', 'present_ratio',
                'past_ratio', 'ner_ratio']

syntactic_pos_tags = ['.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'AFX', 'CC',
                'CD', 'DT', 'EX', 'FW', 'HYPH', 'IN', 'JJ', 'JJR',
                'JJS', 'LS', 'MD', 'NIL', 'NN', 'NNP', 'NNPS', 'NNS', 'PDT', 'POS', 'PRP', 'PRP$', 'RB', 'RBR', 'RBS',
                'RP', 'TO', 'UH', 'VB', 'VBD',
                'VBG', 'VBN', 'VBP', 'VBZ', 'WDT', 'WP', 'WP$', 'WRB', 'SP', 'ADD', 'NFP', 'GW', 'XX', 'BES', 'HVS',
                '_SP', 'PUNCT', 'BRACKETS', 'QUOTATION',
                'SYMBOL', 'ADJECTIVE', 'COMMON_NOUN', 'PROPER_NOUN', 'ADVERB', 'VERB', 'WH', 'DETERMINER', 'PRONOUN',
                'CONJUNCTION_ADPOSITION', 'SPACE', 'AUX_SPECIAL']

syntactic_dependency_features = ['ROOT', 'acl', 'acomp', 'advcl', 'advmod', 'agent', 'amod', 'appos', 'attr', 'aux', 'auxpass', 'case',
                'cc',
                'ccomp', 'compound', 'conj', 'csubj', 'csubjpass', 'dative', 'dep', 'det', 'dobj', 'expl', 'intj',
                'mark',
                'meta', 'neg', 'nmod', 'npadvmod', 'nsubj', 'nsubjpass', 'nummod', 'oprd', 'parataxis', 'pcomp', 'pobj',
                'poss', 'preconj', 'predet', 'prep', 'prt', 'punct', 'quantmod', 'relcl', 'xcomp']



discourse_feats = ['mean_imbalance_root', 'mean_total_imbalance', 'std_imbalance_root', 'std_total_imbalance',
                   'Contrast', 'Enablement', 'Evaluation', 'textual-organization', 'Condition', 'Joint', 'Background',
                   'Temporal',
                   'Attribution', 'Manner-Means', 'Topic-Comment', 'Summary', 'Comparison', 'Elaboration',
                   'Explanation',
                   'Topic-Change', 'same-unit', 'Cause', 'Contrast_NN', 'Contrast_SN', 'Contrast_NS', 'Enablement_NN',
                   'Enablement_SN', 'Enablement_NS', 'Evaluation_NN', 'Evaluation_SN', 'Evaluation_NS',
                   'textual-organization_NN',
                   'textual-organization_SN', 'textual-organization_NS', 'Condition_NN', 'Condition_SN', 'Condition_NS',
                   'Joint_NN', 'Joint_SN', 'Joint_NS', 'Background_NN', 'Background_SN', 'Background_NS', 'Temporal_NN',
                   'Temporal_SN', 'Temporal_NS', 'Attribution_NN', 'Attribution_SN', 'Attribution_NS',
                   'Manner-Means_NN',
                   'Manner-Means_SN', 'Manner-Means_NS', 'Topic-Comment_NN', 'Topic-Comment_SN', 'Topic-Comment_NS',
                   'Summary_NN',
                   'Summary_SN', 'Summary_NS', 'Comparison_NN', 'Comparison_SN', 'Comparison_NS', 'Elaboration_NN',
                   'Elaboration_SN', 'Elaboration_NS', 'Explanation_NN', 'Explanation_SN', 'Explanation_NS',
                   'Topic-Change_NN',
                   'Topic-Change_SN', 'Topic-Change_NS', 'same-unit_NN', 'same-unit_SN', 'same-unit_NS', 'Cause_NN',
                   'Cause_SN',
                   'Cause_NS', 'NS', 'SN', 'NN_']
syntactic_tree_features = ['mean_ramification_factor', 'mean_tree_width', 'mean_tree_depth', 'std_ramification_factor',
                'std_tree_width', 'std_tree_depth']



dependency_paper = ['mean_ramification_factor', 'mean_tree_width', 'mean_tree_depth', 'std_ramification_factor',
                'std_tree_width', 'std_tree_depth','percentage_of_modifiers', 'freq_adv_dep', 'ratio_of_freq_mod_verbs',
                'percentage_verbs_in_complex_tenses','ROOT', 'acl', 'acomp', 'advcl', 'advmod', 'agent', 'amod', 'appos', 'attr', 'aux', 'auxpass', 'case',
                'cc',
                'ccomp', 'compound', 'conj', 'csubj', 'csubjpass', 'dative', 'dep', 'det', 'dobj', 'expl', 'intj',
                'mark',
                'meta', 'neg', 'nmod', 'npadvmod', 'nsubj', 'nsubjpass', 'nummod', 'oprd', 'parataxis', 'pcomp', 'pobj',
                'poss', 'preconj', 'predet', 'prep', 'prt', 'punct', 'quantmod', 'relcl', 'xcomp']


syntactic_pos_tags_with_freq = ["freq_comparative_and_superlative_adjectives_and_adverbs", 'present_ratio',
                'past_ratio', 'ner_ratio','.', ',', '-LRB-', '-RRB-', '``', '""', "''", ':', '$', '#', 'AFX', 'CC',
                'CD', 'DT', 'EX', 'FW', 'HYPH', 'IN', 'JJ', 'JJR',
                'JJS', 'LS', 'MD', 'NIL', 'NN', 'NNP', 'NNPS', 'NNS', 'PDT', 'POS', 'PRP', 'PRP$', 'RB', 'RBR', 'RBS',
                'RP', 'TO', 'UH', 'VB', 'VBD',
                'VBG', 'VBN', 'VBP', 'VBZ', 'WDT', 'WP', 'WP$', 'WRB', 'SP', 'ADD', 'NFP', 'GW', 'XX', 'BES', 'HVS',
                '_SP', 'PUNCT', 'BRACKETS', 'QUOTATION',
                'SYMBOL', 'ADJECTIVE', 'COMMON_NOUN', 'PROPER_NOUN', 'ADVERB', 'VERB', 'WH', 'DETERMINER', 'PRONOUN',
                'CONJUNCTION_ADPOSITION', 'SPACE', 'AUX_SPECIAL']




feature_set_with_subgroups = {
    "reading_easiness": reading_easiness,
    "dictionary_feats": dictionary_feats,
    "char_features": char_features,
    "sentence_feats": sentence_feats,
    "word_features": word_features,
    "discourse_feats": discourse_feats,
    "paper_pos": syntactic_pos_tags_with_freq,
    "dependency_paper": dependency_paper,
}


def run_ablation(train, test, parameters, seed, features):
    training = pd.read_csv(train,
                           delimiter='\t', quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                           lineterminator="\n", index_col=False)
    test = pd.read_csv(test,
                       delimiter='\t', quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                       lineterminator="\n", index_col=False)

    training = training.drop(columns=["Unnamed: 0"], errors="ignore")
    test = test.drop(columns=["Unnamed: 0"], errors="ignore")
    test = test.sample(frac=1).reset_index(drop=True)

    training = training.fillna(0)
    test = test.fillna(0)


    X_train, X_test, y_train, y_test, train_ids, test_ids = read_in_files(training, test, features)



    X_test = X_test.reindex(columns=X_train.columns)

    print("Current Model: Log Reg")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("log_reg", LogisticRegression(random_state=seed))
         ])


    print("Parameters: ", parameters)
    with open(parameters, "r") as f:
        result = json.load(f)

    best_params = result["best_params"]
    pipe.set_params(**best_params)


    pipe.fit(X_train, y_train)

    orig_acc = pipe.score(X_test, y_test)
    print("Orig Acc: ", orig_acc)

    accuracy_scores = {}
    X_train_orig = X_train
    X_test_org = X_test
    for key, feature_combination in feature_set_with_subgroups.items():
        X_train = X_train_orig
        X_test = X_test_org
        X_train = X_train.drop(columns=feature_combination, errors="ignore")
        X_test = X_test.drop(columns=feature_combination, errors="ignore")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_pred = y_pred.tolist()
        acc = accuracy_score(y_test, y_pred)
        accuracy_scores[key] = acc
    for key, value in accuracy_scores.items():
        orig_acc_100 = orig_acc * 100
        value_100 = value * 100
        deterioration_in_percent = 100 - ((value_100 / orig_acc_100) * 100)
        deterioration_in_percent = deterioration_in_percent * -1
        print(f"{key}: {round(value,4)*100 :>15} {round(deterioration_in_percent, 2) :>20}%")



def read_in_files(train, val, features):
    ids_train = train["author_id"]
    ids_test = val["author_id"]

    print("Used Features")
    print(features)
    X_train = train[features]
    y_train = train["label"]
    X_val = val[features]
    y_val = val["label"]
    return  X_train, X_val, y_train, y_val, ids_train, ids_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog='inference_log_reg.py',
        description='Inference for Log Reg',
        epilog='Produces prediction results and outputs the predictions')
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--train_file', type=str)
    parser.add_argument('--test_file', type=str)
    parser.add_argument('--parameters', type=str)
    parser.add_argument('--features', type=str)
    args = parser.parse_args()
    dataset_key = args.dataset
    seed = args.seed
    train_set = args.train_file
    test_set = args.test_file
    parameters = args.parameters
    features_file =args.features

    with open(features_file, "rb") as f:
        features = pickle.load(f)
    run_ablation(train_set, test_set, parameters, seed, features)

