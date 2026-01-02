# ==============================
# app.py - Chatbot Mythologie Grecque avec Streamlit
# ==============================

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# 1. Charger le texte
with open("mythologie.txt", "r", encoding="utf-8") as file:
    text = file.read()

# 2. Prétraitement : découpage en phrases
sentences = re.split(r'[.!?]\s+', text)

# 3. Fonction pour récupérer la phrase la plus pertinente
def get_most_relevant_sentence(user_query, sentences):
    corpus = sentences + [user_query]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=[
            "le", "la", "les", "un", "une", "des", "et", "ou", "de", "du",
            "à", "en", "que", "qui", "pour", "dans", "ce", "ces", "sur"
        ]
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    best_index = similarities.argmax()
    return sentences[best_index]

# 4. Fonction chatbot
def chatbot(user_input):
    user_input = user_input.lower().strip()
    if user_input in ["bye", "au revoir", "quit", "exit"]:
        return "Au revoir !"
    response = get_most_relevant_sentence(user_input, sentences)
    if response is None or len(response.strip()) == 0:
        return "Désolé, je n’ai pas trouvé d’information pertinente."
    return response

# 5. Interface Streamlit
def main():
    st.set_page_config(page_title="Chatbot Mythologie Grecque")
    st.title("🤖 Chatbot Mythologie Grecque")
    st.write("Pose une question sur la mythologie grecque 👇")
    
    user_input = st.text_input("Votre question :")
    
    if user_input:
        response = chatbot(user_input)
        st.markdown("**Réponse :**")
        st.write(response)

if __name__ == "__main__":
    main()
