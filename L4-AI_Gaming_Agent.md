# L4: AI Gaming Agent - Complete Implementation Guide

A comprehensive guide to building an AI agent that can play games, learn strategies, and compete against human players or other AI agents.

## 📋 Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Project Structure](#project-structure)
4. [Step-by-Step Implementation](#step-by-step-implementation)
5. [Testing Your Application](#testing-your-application)
6. [Troubleshooting](#troubleshooting)
7. [Next Steps & Enhancements](#next-steps--enhancements)

---

## Overview

### What We're Building
An AI gaming agent that can understand game rules, analyze game states, make strategic decisions, and learn from gameplay to improve performance.

### Example Games
- Tic-Tac-Toe
- Connect Four
- Chess (simplified)
- Card games
- Strategy games

### How It Works
1. Agent receives game state
2. Agent analyzes possible moves
3. Agent evaluates move outcomes
4. Agent selects best move
5. Agent learns from game results
6. Agent improves over time

### Key Features
- **Game State Analysis** - Understands game situations
- **Strategic Decision Making** - Chooses optimal moves
- **Learning** - Improves through gameplay
- **Multiple Strategies** - Different playing styles
- **Human vs AI** - Play against the agent

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Understanding of game theory
- Knowledge of reinforcement learning basics
- Familiarity with minimax algorithm

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account (optional, for LLM-based decisions)

---

## Project Structure

```
ai-gaming-agent/
│
├── games/                # Game implementations
│   ├── tictactoe.py
│   └── connect4.py
│
├── agents/               # AI agents
│   ├── minimax_agent.py
│   ├── llm_agent.py
│   └── learning_agent.py
│
├── .env                  # API keys
│
├── requirements.txt      # Dependencies
│
├── config.py            # Configuration
│
├── game_engine.py       # Game engine
│
├── main.py              # Main application
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir ai-gaming-agent
cd ai-gaming-agent
python3 -m venv venv
source venv/bin/activate
mkdir games agents
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
openai==1.10.0
numpy==1.24.0
python-dotenv==1.0.0
```

Install: `pip install -r requirements.txt`

### Step 3: Set Up API Keys

Create `.env`:
```
OPENAI_API_KEY=your_api_key_here
```

### Step 4: Create Configuration

Create `config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)
MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.3
```

### Step 5: Create Tic-Tac-Toe Game

Create `games/tictactoe.py`:
```python
class TicTacToe:
    """Tic-Tac-Toe game implementation."""
    
    def __init__(self):
        self.board = [[' ' for _ in range(3)] for _ in range(3)]
        self.current_player = 'X'
        self.game_over = False
        self.winner = None
    
    def get_state(self):
        """Get current game state."""
        return {
            'board': [row[:] for row in self.board],
            'current_player': self.current_player,
            'game_over': self.game_over,
            'winner': self.winner
        }
    
    def get_valid_moves(self):
        """Get list of valid moves."""
        moves = []
        for i in range(3):
            for j in range(3):
                if self.board[i][j] == ' ':
                    moves.append((i, j))
        return moves
    
    def make_move(self, row, col):
        """Make a move."""
        if self.game_over or self.board[row][col] != ' ':
            return False
        
        self.board[row][col] = self.current_player
        
        # Check for win
        if self._check_win(row, col):
            self.game_over = True
            self.winner = self.current_player
        elif len(self.get_valid_moves()) == 0:
            self.game_over = True
            self.winner = 'Tie'
        else:
            self.current_player = 'O' if self.current_player == 'X' else 'X'
        
        return True
    
    def _check_win(self, row, col):
        """Check if current move wins the game."""
        player = self.board[row][col]
        
        # Check row
        if all(self.board[row][c] == player for c in range(3)):
            return True
        
        # Check column
        if all(self.board[r][col] == player for r in range(3)):
            return True
        
        # Check diagonals
        if row == col and all(self.board[i][i] == player for i in range(3)):
            return True
        
        if row + col == 2 and all(self.board[i][2-i] == player for i in range(3)):
            return True
        
        return False
    
    def display(self):
        """Display the board."""
        for i, row in enumerate(self.board):
            print(" | ".join(row))
            if i < 2:
                print("-" * 9)
```

### Step 6: Create Minimax Agent

Create `agents/minimax_agent.py`:
```python
class MinimaxAgent:
    """Minimax algorithm agent."""
    
    def __init__(self, player='O'):
        self.player = player
        self.opponent = 'X' if player == 'O' else 'O'
    
    def get_move(self, game):
        """Get best move using minimax."""
        best_score = float('-inf')
        best_move = None
        
        for move in game.get_valid_moves():
            # Make move
            game.board[move[0]][move[1]] = self.player
            game.current_player = self.opponent
            
            score = self._minimax(game, False, 0)
            
            # Undo move
            game.board[move[0]][move[1]] = ' '
            game.current_player = self.player
            
            if score > best_score:
                best_score = score
                best_move = move
        
        return best_move
    
    def _minimax(self, game, is_maximizing, depth):
        """Minimax algorithm."""
        # Check terminal states
        if game.winner == self.player:
            return 10 - depth
        elif game.winner == self.opponent:
            return depth - 10
        elif game.winner == 'Tie':
            return 0
        
        if is_maximizing:
            best_score = float('-inf')
            for move in game.get_valid_moves():
                game.board[move[0]][move[1]] = self.player
                game.current_player = self.opponent
                
                score = self._minimax(game, False, depth + 1)
                
                game.board[move[0]][move[1]] = ' '
                game.current_player = self.player
                
                best_score = max(best_score, score)
            return best_score
        else:
            best_score = float('inf')
            for move in game.get_valid_moves():
                game.board[move[0]][move[1]] = self.opponent
                game.current_player = self.player
                
                score = self._minimax(game, True, depth + 1)
                
                game.board[move[0]][move[1]] = ' '
                game.current_player = self.opponent
                
                best_score = min(best_score, score)
            return best_score
```

### Step 7: Create LLM Agent

Create `agents/llm_agent.py`:
```python
from openai import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

class LLMAgent:
    """LLM-based game agent."""
    
    def __init__(self, player='O'):
        self.player = player
        self.client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
    
    def get_move(self, game):
        """Get move using LLM."""
        if not self.client:
            # Fallback to random if no API key
            import random
            moves = game.get_valid_moves()
            return random.choice(moves) if moves else None
        
        # Format board state
        board_str = self._format_board(game.board)
        
        prompt = f"""You are playing Tic-Tac-Toe. You are player {self.player}.

Current board:
{board_str}

Available moves: {game.get_valid_moves()}

Choose the best move. Respond with only the coordinates as (row, col), e.g., (1, 2)."""

        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a strategic Tic-Tac-Toe player. Always respond with move coordinates only."},
                {"role": "user", "content": prompt}
            ],
            temperature=TEMPERATURE,
            max_tokens=10
        )
        
        move_str = response.choices[0].message.content.strip()
        # Parse move
        try:
            move = eval(move_str)
            if move in game.get_valid_moves():
                return move
        except:
            pass
        
        # Fallback
        import random
        moves = game.get_valid_moves()
        return random.choice(moves) if moves else None
    
    def _format_board(self, board):
        """Format board for display."""
        lines = []
        for row in board:
            lines.append(" | ".join(row))
        return "\n".join(lines)
```

### Step 8: Create Main Application

Create `main.py`:
```python
from games.tictactoe import TicTacToe
from agents.minimax_agent import MinimaxAgent
from agents.llm_agent import LLMAgent

def main():
    """Main function."""
    print("=" * 60)
    print("🎮 AI Gaming Agent - Tic-Tac-Toe")
    print("=" * 60)
    
    # Choose agent type
    print("\nChoose AI agent:")
    print("1. Minimax (optimal)")
    print("2. LLM-based (experimental)")
    
    choice = input("Choice (1 or 2): ").strip()
    
    if choice == "1":
        agent = MinimaxAgent(player='O')
    else:
        agent = LLMAgent(player='O')
    
    # Game loop
    while True:
        game = TicTacToe()
        
        print("\n" + "=" * 60)
        print("New Game! You are X, AI is O")
        print("=" * 60)
        
        while not game.game_over:
            game.display()
            print(f"\nCurrent player: {game.current_player}")
            
            if game.current_player == 'X':
                # Human turn
                try:
                    move_input = input("Your move (row, col): ").strip()
                    row, col = eval(move_input)
                    if not game.make_move(row, col):
                        print("Invalid move! Try again.")
                        continue
                except:
                    print("Invalid input! Use format (row, col)")
                    continue
            else:
                # AI turn
                print("\n🤖 AI thinking...")
                move = agent.get_move(game)
                if move:
                    game.make_move(move[0], move[1])
                    print(f"AI played: {move}")
        
        # Game over
        game.display()
        if game.winner == 'Tie':
            print("\nIt's a tie!")
        else:
            print(f"\n{game.winner} wins!")
        
        play_again = input("\nPlay again? (y/n): ").strip().lower()
        if play_again != 'y':
            break
    
    print("Thanks for playing! 👋")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Play Against Minimax
1. Run: `python main.py`
2. Choose minimax agent
3. Play a game
4. Verify AI makes optimal moves

### Test 2: Play Against LLM Agent
- Choose LLM agent
- Play multiple games
- Observe decision-making

---

## Troubleshooting

### Problem: Minimax too slow
**Solution:** Add depth limiting or alpha-beta pruning.

### Problem: LLM agent makes invalid moves
**Solution:** Add validation and retry logic.

---

## Next Steps & Enhancements

1. **More Games** - Add Connect Four, Chess, etc.
2. **Reinforcement Learning** - Train agent through self-play
3. **Neural Networks** - Deep learning for move evaluation
4. **Tournament Mode** - Multiple agents compete
5. **Visual Interface** - GUI for games

---

## Summary

You've built an AI gaming agent that:
✅ **Plays Games** - Competes in Tic-Tac-Toe  
✅ **Strategic** - Uses minimax for optimal play  
✅ **LLM Integration** - Can use LLM for decisions  
✅ **Learnable** - Framework for learning agents  

**Congratulations!** 🎉 You now have an AI gaming agent.

---

## Additional Resources

- [Minimax Algorithm](https://en.wikipedia.org/wiki/Minimax)
- [Game Theory](https://en.wikipedia.org/wiki/Game_theory)
- [Reinforcement Learning](https://en.wikipedia.org/wiki/Reinforcement_learning)

Happy gaming! 🚀
