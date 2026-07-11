import random

number = random.randint(1, 10)

for i in range(10):  # loop for 10 attempts
    guess = int(input(f"[Attempt {i+1}/10] Guess a number between 1 and 10: "))
    
    if guess == number:
        print("🎉 Correct! You guessed it!")
        break
    else:
        print("❌ Wrong! Try again.")

print(f"The correct number was: {number}")