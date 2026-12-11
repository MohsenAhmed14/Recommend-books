
import streamlit as st
import pandas as pd
import joblib

data = joblib.load(r'C:\Users\mohse\recommendation_data.pkl')

train_data = data['train_data']
books = data['books']
book_ids = data['book_ids']
item_knn = data['item_knn']
item_user_sparse = data['item_user_sparse']


def recommend_books(user_id, top_n=5):

    user_history = train_data[
        train_data['user_id'] == user_id
    ][['book_id', 'rating']]

    if user_history.empty:
        return pd.DataFrame()

    all_similar_items = []

    for _, row in user_history.iterrows():

        book_id = row['book_id']
        rating = row['rating']

        book_index = book_ids.get_loc(book_id)

        distances, indices = item_knn.kneighbors(
            item_user_sparse[book_index],
            n_neighbors=11
        )

        neighbor_indices = indices[0][1:]
        neighbor_ids = book_ids[neighbor_indices]
        neighbor_similarities = 1 - distances[0][1:]

        similar_items = pd.DataFrame({
            'book_id': neighbor_ids,
            'similarity': neighbor_similarities,
            'source_rating': rating
        })

        all_similar_items.append(similar_items)

    all_similar_items = pd.concat(
        all_similar_items,
        ignore_index=True
    )

    all_similar_items = all_similar_items[
        ~all_similar_items['book_id'].isin(user_history['book_id'])
    ]

    all_similar_items['weighted_rating'] = (
        all_similar_items['similarity'] *
        all_similar_items['source_rating']
    )

    recommendations = all_similar_items.groupby('book_id').agg(
        weighted_sum=('weighted_rating', 'sum'),
        similarity_sum=('similarity', 'sum')
    )

    recommendations['predicted_rating'] = (
        recommendations['weighted_sum'] /
        recommendations['similarity_sum']
    )

    recommendations = recommendations.reset_index()

    recommendations = recommendations.merge(
        books[['book_id', 'title', 'authors']],
        on='book_id'
    )

    recommendations = recommendations.sort_values(
        by='predicted_rating',
        ascending=False
    )

    return recommendations.head(top_n)


st.title("Book Recommendation System")

st.write(
    "Discover books you might like using "
    "Item-Based Collaborative Filtering."
)

user_id = st.number_input(
    "Enter User ID",
    min_value=1,
    step=1
)

if st.button("Recommend Books"):

    results = recommend_books(user_id)

    if results.empty:
        st.warning("No recommendations found for this user.")

    else:
        st.success("Your Top 5 Book Recommendations")

        st.dataframe(
            results[['title', 'authors', 'predicted_rating']],
            use_container_width=True
        )