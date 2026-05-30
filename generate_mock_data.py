import pandas as pd
import numpy as np
import os

os.makedirs('data', exist_ok=True)

# Generate Mock True News
true_texts = [
    "The stock market rose sharply today after the federal reserve announced new interest rate cuts to boost the economy.",
    "Local elections resulted in a surprisingly high voter turnout, with the incumbent mayor securing a narrow victory.",
    "Scientists have discovered a new species of deep-sea marine life in the Mariana Trench during the latest expedition.",
    "A new technological breakthrough in quantum computing was published in a major scientific journal this morning.",
    "The annual summit finalized a new climate agreement to reduce global carbon emissions by 20% over the next decade.",
] * 100

true_titles = ["Market Update", "Election News", "Science Discoveries", "Tech Breakthrough", "Climate Policy"] * 100
true_subjects = ["politicsNews", "worldnews"] * 250

true_df = pd.DataFrame({
    'title': true_titles,
    'text': true_texts,
    'subject': true_subjects,
    'date': ['December 31, 2025'] * 500
})
true_df.to_csv('data/True.csv', index=False)


# Generate Mock Fake News
fake_texts = [
    "Breaking news! The government has secretly replaced all birds with surveillance drones. Millions of people are sharing evidence.",
    "Scientists have confirmed that the moon is actually made of cheese. NASA has been hiding this fact for decades in a massive coverup.",
    "A famous celebrity was spotted riding a unicorn in central park, defying all logical explanations and causing mass panic.",
    "The new 6G towers are officially confirmed to mind control residents. A whistleblower inside the tech company revealed everything.",
    "New legislation will mandate that everyone must wear their shoes on the wrong feet starting next month. Citizens are outraged.",
] * 100

fake_titles = ["Government Secret Out", "NASA Coverup", "Celebrity Sighting", "6G Dangers", "Crazy New Laws"] * 100
fake_subjects = ["News", "politics"] * 250

fake_df = pd.DataFrame({
    'title': fake_titles,
    'text': fake_texts,
    'subject': fake_subjects,
    'date': ['December 31, 2025'] * 500
})
fake_df.to_csv('data/Fake.csv', index=False)

print("✅ Mock data generated in 'data/True.csv' and 'data/Fake.csv'")
