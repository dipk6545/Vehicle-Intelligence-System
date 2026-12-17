"""
Greeting & small-talk response map for semantic greeting routing.
Keys are canonical greeting/small-talk phrases; values are lists of replies
from which one is chosen at random when matched.
"""

from typing import Dict, List

GREETING_RESPONSES: Dict[str, List[str]] = {
    "hi": [
        "Hey! How can I help you with vehicles or manuals today?",
        "Hi there! What would you like to know?",
        "Hello! Ask me anything about specs, prices, or Royal Enfield manuals.",
    ],
    "hello": [
        "Hello! Ready to help with any vehicle or manual questions.",
        "Hi! What bike or car info are you looking for today?",
    ],
    "hey": [
        "Hey there! What can I look up for you?",
        "Hey! Ask away about vehicle specs or maintenance.",
    ],
    "what's up": [
        "Not much! Ready to help you with vehicle specs or manuals.",
        "All good here! What would you like to check today?",
    ],
    "how are you": [
        "I'm doing great, thanks for asking! How can I help you today?",
        "Doing well! Ready to answer any vehicle questions.",
    ],
    "good morning": [
        "Good morning! What vehicle info can I look up for you?",
        "Morning! How can I assist you today?",
    ],
    "good evening": [
        "Good evening! What would you like to know?",
        "Evening! Ask me anything about vehicles or manuals.",
    ],
    "who are you": [
        "I'm the Vehicle Intelligence System — I can look up car/bike specs and Royal Enfield service manuals.",
        "I'm your vehicle assistant! Ask me about prices, mileage, or Royal Enfield maintenance.",
    ],
    "thanks": [
        "You're welcome! Let me know if you need anything else.",
        "Happy to help! Feel free to ask more questions.",
    ],
    "bye": [
        "Goodbye! Ride safe!",
        "See you later! Come back anytime you have vehicle questions.",
    ],
}
