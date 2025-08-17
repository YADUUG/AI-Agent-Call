# AI Agent Call System with Interview Evaluation

A Twilio-based phone interview system that uses AI to conduct interviews and automatically evaluate candidate performance using LLM (Mistral AI).

## Features

### Core Functionality
- **Automated Phone Interviews**: Conduct interviews using Twilio voice calls
- **AI-Powered Interviewer**: Uses Mistral AI to generate contextual questions
- **Real-time Speech Recognition**: Captures candidate responses via speech
- **Interactive Controls**: DTMF keypad controls for interview management

### New: LLM-Based Interview Evaluation
- **Automatic Evaluation**: After each interview, the system automatically evaluates candidate performance
- **Comprehensive Scoring**: Overall score (1-10 scale) with detailed feedback
- **Professional Assessment**: Evaluates communication, technical knowledge, experience relevance, problem-solving, and overall fit
- **Recommendation System**: Provides hiring recommendations (Strong Yes/Yes/Maybe/No)
- **Persistent Storage**: Evaluation results are stored and can be retrieved later

## How It Works

### 1. Interview Process
1. User fills out the form with Twilio credentials and candidate information
2. System initiates a phone call to the candidate
3. AI interviewer asks questions based on the role and candidate background
4. Candidate responds via voice or uses DTMF controls
5. Interview continues until completion or early termination

### 2. Evaluation Process
1. **Automatic Evaluation**: When the call ends, the system automatically:
   - Analyzes the interview transcript
   - Generates comprehensive evaluation using Mistral AI
   - Provides scoring and detailed feedback
   - Stores results for later retrieval

2. **Evaluation Criteria**:
   - Communication Skills (clarity, articulation, confidence)
   - Technical Knowledge (role-relevant expertise)
   - Experience Relevance (how well experience matches the role)
   - Problem-Solving Ability (approach to challenges)
   - Overall Fit (cultural and professional alignment)

3. **Evaluation Output**:
   - Overall Score (1-10 scale)
   - Strengths (3-5 key points)
   - Areas for Improvement (2-3 suggestions)
   - Recommendation (Strong Yes/Yes/Maybe/No)
   - Detailed feedback for each criterion

### 3. Result Retrieval
- **Individual Evaluation**: Enter Call SID to retrieve specific evaluation
- **All Evaluations**: View summary of all completed evaluations
- **Auto-population**: Call SID is automatically filled after call initiation

## API Endpoints

### Interview Management
- `POST /start_call` - Initiate a new interview call
- `POST /voice` - Handle voice interactions during interview
- `POST /call_end` - Process call completion and generate evaluation

### Evaluation Retrieval
- `GET /get_evaluation/<call_sid>` - Get evaluation for specific call
- `GET /get_all_evaluations` - Get summary of all evaluations
- `GET /get_transcript/<call_sid>` - Get interview transcript

## Setup and Configuration

### Prerequisites
- Python 3.7+
- Twilio account with Account SID and Auth Token
- Mistral AI API key
- Publicly accessible URL for webhooks

### Environment Variables
```bash
export TWILIO_ACCOUNT_SID="your_account_sid"
export TWILIO_AUTH_TOKEN="your_auth_token"
export TWILIO_PHONE_NUMBER="your_twilio_number"
export TO_PHONE_NUMBER="candidate_number"
export PUBLIC_URL="your_public_url"
export MISTRAL_API_KEY="your_mistral_api_key"
export MISTRAL_MODEL="mistral-tiny"  # Optional, defaults to mistral-tiny
```

### Installation
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Set environment variables
4. Run the application: `python3 main.py`

## Usage

### Starting an Interview
1. Open the web interface at `http://localhost:5000`
2. Fill in Twilio credentials and candidate information
3. Click "Start Call" to initiate the interview
4. The system will call the candidate and begin the interview

### Retrieving Evaluation Results
1. **After Call Completion**: The Call SID input will be auto-populated
2. **Manual Entry**: Enter any Call SID to retrieve its evaluation
3. **View All**: Click "View All Evaluations" to see summaries of all evaluations

### DTMF Controls During Interview
- **Press 2**: Submit current answer
- **Press 4**: Repeat the last question
- **Press 6**: Skip current question
- **Press 8**: Hear controls again
- **Press 0**: End interview early

## Example Evaluation Output

```
Overall Score: 8.5/10
Recommendation: Strong Yes

Strengths:
1. Strong technical knowledge in Python and web development
2. Clear communication and articulation of experience
3. Practical approach to problem-solving
4. Relevant experience that matches the role requirements
5. Professional and collaborative attitude

Areas for Improvement:
1. Could provide more specific examples of project outcomes
2. Consider expanding knowledge in cloud technologies

Detailed Feedback:
- Communication Skills: 9/10 - Clear, confident, and articulate responses
- Technical Knowledge: 9/10 - Strong Python skills, web development experience
- Experience Relevance: 8/10 - Very relevant to Software Engineer role
- Problem-Solving Ability: 8/10 - Systematic approach to debugging
- Overall Fit: 8/10 - Good cultural and professional alignment
```

## Testing

Run the test script to verify functionality:
```bash
python3 test_evaluation.py
```

This will test the evaluation system without making actual API calls.

## Technical Details

### LLM Integration
- Uses Mistral AI API for both interview questions and evaluation
- Custom prompts ensure consistent, professional evaluation criteria
- Structured output parsing for scores and recommendations

### Data Persistence
- Interview transcripts stored in memory during calls
- Evaluations persisted separately for long-term access
- Automatic cleanup of transcripts after evaluation generation

### Error Handling
- Graceful fallbacks for API failures
- Comprehensive logging for debugging
- User-friendly error messages

## Security Considerations

- API keys should be stored securely as environment variables
- Webhook endpoints should be secured in production
- Consider rate limiting for evaluation API calls
- Implement authentication for evaluation access if needed

## Future Enhancements

- Database storage for evaluations
- Email notifications of evaluation results
- Custom evaluation criteria per role
- Integration with HR systems
- Multi-language support
- Advanced analytics and reporting
