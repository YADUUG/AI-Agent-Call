import os
import argparse
import logging
from datetime import datetime
from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from twilio.rest import Client
import requests
import json
from urllib.parse import quote

# Global storage for transcripts and evaluations
CALL_TRANSCRIPTS = {}
INTERVIEW_EVALUATIONS = {}  # Store evaluations separately to persist them


class MistralChatCompletion:
    def __init__(self, system_prompt: str, model: str = None, max_tokens: int = 500):
        self.system_prompt = system_prompt
        self.model = model or os.environ.get("MISTRAL_MODEL", "mistral-small-latest")
        self.api_key = os.environ.get(
            "MISTRAL_API_KEY", "V2XyFaWHdLwkddSwsjOMUp9RXPboNU7J"
        )
        if not self.api_key:
            raise ValueError("MISTRAL_API_KEY environment variable is required")
        self.max_tokens = max_tokens

    def get_response(self, transcript):
        url = "https://api.mistral.ai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        messages = [{"role": "system", "content": self.system_prompt}]
        if not transcript:
            # Add a default user message to start the conversation
            messages.append({"role": "user", "content": "Hello"})
        else:
            for i, text in enumerate(reversed(transcript)):
                messages.insert(
                    1, {"role": "user" if i % 2 == 0 else "assistant", "content": text}
                )
        data = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        # Debug: print payload
        logging.error(f"Mistral API payload: {json.dumps(data, indent=2)}")
        try:
            response = requests.post(url, headers=headers, json=data)
            # Debug: print response content
            logging.error(
                f"Mistral API response: {response.status_code} {response.text}"
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            logging.exception("Error in MistralChatCompletion.get_response")
            raise


def get_dynamic_interview_prompt(name, location, interview_role):
    return (
        f"You are an interviewer for {interview_role}. Candidate is {name} from {location}.\n"
        f"Ask one direct question. No explanations. No meta-talk.\n"
        f"Good: 'Tell me about your {interview_role} experience.'\n"
        f"Bad: 'Based on your answer, let me ask about...'"
    )


def get_button_controls_message():
    return (
        "Here are your interview controls: "
        "Press 2 to submit your answer, "
        "Press 4 to repeat the current question, "
        "Press 6 to skip the current question, "
        "Press 8 to hear these controls again, "
        "or Press 0 to end the interview early. "
        "You can also speak your answer directly."
    )


def get_interview_evaluation_prompt(name, location, interview_role):
    return (
        f"You are an expert HR professional evaluating a job interview for the {interview_role} position. "
        f"The candidate is {name} from {location}. "
        f"\n\nEVALUATION CRITERIA:\n"
        f"1. Communication Skills (clarity, articulation, confidence)\n"
        f"2. Technical Knowledge (relevant to {interview_role})\n"
        f"3. Experience Relevance (how well their experience matches the role)\n"
        f"4. Problem-Solving Ability (how they approach challenges)\n"
        f"5. Overall Fit (cultural and professional alignment)\n"
        f"\n\nREQUIRED OUTPUT FORMAT:\n"
        f"Overall Score: [X.X]/10\n"
        f"Recommendation: [Strong Yes/Yes/Maybe/No]\n"
        f"\nStrengths:\n"
        f"1. [First strength]\n"
        f"2. [Second strength]\n"
        f"3. [Third strength]\n"
        f"\nAreas for Improvement:\n"
        f"1. [First area]\n"
        f"2. [Second area]\n"
        f"\nDetailed Feedback:\n"
        f"- Communication Skills: [X]/10 - [specific feedback]\n"
        f"- Technical Knowledge: [X]/10 - [specific feedback]\n"
        f"- Experience Relevance: [X]/10 - [specific feedback]\n"
        f"- Problem-Solving Ability: [X]/10 - [specific feedback]\n"
        f"- Overall Fit: [X]/10 - [specific feedback]\n"
        f"\nBe professional, constructive, and specific in your feedback. "
        f"Base your evaluation solely on the interview transcript provided."
    )


def evaluate_interview_with_llm(transcript, name, location, interview_role):
    """Evaluate interview using LLM and return structured feedback"""
    try:
        # Check if transcript has enough content for meaningful evaluation
        if len(transcript) < 3:  # Need at least metadata + 1 Q&A pair
            return {
                "error": "Insufficient interview content for evaluation. The call may not have been answered or was too short.",
                "overall_score": 0,
                "recommendation": "Unable to evaluate - insufficient data",
                "detailed_feedback": "This interview could not be evaluated because there was insufficient content. This usually happens when:\n- The call was not answered\n- The call was too short\n- There were technical issues during the interview\n\nPlease ensure the candidate completes the interview before evaluation.",
                "evaluation_timestamp": datetime.now().isoformat(),
            }

        # Extract Q&A from transcript (skip metadata)
        qa_pairs = []
        current_qa = {"question": "", "answer": ""}
        control_inputs = 0
        short_responses = 0
        total_items = 0

        for i, item in enumerate(transcript[1:], 1):  # Skip first metadata item
            if isinstance(item, str):
                total_items += 1

                # Count control inputs and short responses
                if item.strip() in ["0", "2", "4", "6", "8"]:
                    control_inputs += 1
                    continue
                elif len(item.strip()) < 3:
                    short_responses += 1
                    continue

                if i % 2 == 1:  # Odd indices are interviewer questions (assistant)
                    current_qa["question"] = item
                else:  # Even indices are candidate answers (user)
                    current_qa["answer"] = item
                    if current_qa["question"] and current_qa["answer"]:
                        # Only add if both question and answer are meaningful
                        if (
                            len(current_qa["question"].strip()) > 5
                            and len(current_qa["answer"].strip()) > 5
                        ):
                            qa_pairs.append(
                                f"Q: {current_qa['question']}\nA: {current_qa['answer']}"
                            )
                        current_qa = {"question": "", "answer": ""}

        # Analyze the transcript to determine the issue
        logging.info(
            f"Transcript analysis: total_items={total_items}, control_inputs={control_inputs}, short_responses={short_responses}, qa_pairs={len(qa_pairs)}"
        )

        # Check for different failure scenarios
        if total_items == 0:
            return {
                "error": "Call was not answered or disconnected immediately",
                "overall_score": 0,
                "recommendation": "Unable to evaluate - call not answered",
                "detailed_feedback": "This interview could not be evaluated because the call was not answered or was disconnected immediately.\n\nPossible reasons:\n- The candidate did not answer the phone\n- The call was rejected or blocked\n- The phone number was incorrect\n- The call was disconnected before any interaction\n\nPlease verify the phone number and ensure the candidate is available before calling again.",
                "evaluation_timestamp": datetime.now().isoformat(),
            }

        elif (
            control_inputs > 0 and control_inputs >= total_items * 0.6
        ):  # More than 60% are control inputs
            return {
                "error": "Call contained mostly control inputs - likely technical issues or candidate confusion",
                "overall_score": 0,
                "recommendation": "Unable to evaluate - technical issues",
                "detailed_feedback": "This interview could not be evaluated because the call contained mostly control inputs (DTMF tones) rather than meaningful conversation.\n\nThis typically indicates:\n- Technical issues with speech recognition\n- Candidate confusion about how to use the system\n- Poor audio quality preventing speech detection\n- System malfunction during the call\n\nPlease check the system configuration and ensure the candidate understands how to use the interview controls.",
                "evaluation_timestamp": datetime.now().isoformat(),
            }

        elif (
            short_responses > 0 and short_responses >= total_items * 0.5
        ):  # More than 50% are short responses
            return {
                "error": "Call contained mostly short responses - insufficient content for evaluation",
                "overall_score": 0,
                "recommendation": "Unable to evaluate - insufficient responses",
                "detailed_feedback": "This interview could not be evaluated because the responses were too short to provide meaningful assessment.\n\nThis usually happens when:\n- The candidate gave very brief answers\n- There were audio quality issues\n- The candidate was not comfortable speaking\n- The call was too rushed\n\nPlease ensure the candidate provides detailed responses and the audio quality is good before proceeding with the interview.",
                "evaluation_timestamp": datetime.now().isoformat(),
            }

        # Check if we have meaningful Q&A pairs
        if len(qa_pairs) < 1:
            # Determine the specific issue based on what we found
            if control_inputs > 0 and short_responses > 0:
                issue = "control inputs and short responses"
            elif control_inputs > 0:
                issue = "control inputs only"
            elif short_responses > 0:
                issue = "short responses only"
            else:
                issue = "unclear content"

            return {
                "error": f"No meaningful interview content found. The call contained {issue}.",
                "overall_score": 0,
                "recommendation": "Unable to evaluate - no meaningful responses",
                "detailed_feedback": f"This interview could not be evaluated because no meaningful questions and answers were recorded. The call contained {issue}.\n\nThis typically occurs when:\n- The candidate did not answer the phone\n- The call was disconnected before questions were asked\n- Only control inputs (DTMF tones) were recorded\n- There were technical issues preventing speech recognition\n- The candidate was not comfortable speaking\n\nPlease ensure the candidate is available, comfortable with the system, and completes the interview before evaluation.",
                "evaluation_timestamp": datetime.now().isoformat(),
            }

        # Check if we have enough Q&A pairs for meaningful evaluation
        if len(qa_pairs) < 2:  # Need at least 2 Q&A pairs for proper evaluation
            return {
                "error": "Call was too short for meaningful evaluation",
                "overall_score": 0,
                "recommendation": "Unable to evaluate - call too short",
                "detailed_feedback": "This interview could not be evaluated because it was too short to provide a meaningful assessment.\n\nFor proper evaluation, we need:\n- At least 2 complete question-answer pairs\n- Sufficient detail in responses\n- Enough content to assess multiple criteria\n\nCurrent content: Only {len(qa_pairs)} Q&A pair(s) recorded\n\nPlease ensure the candidate completes a full interview with multiple questions before evaluation.",
                "evaluation_timestamp": datetime.now().isoformat(),
            }

        # Fallback: try to extract any meaningful content from transcript
        if not qa_pairs:
            fallback_content = []
            for item in transcript[1:]:
                if isinstance(item, str) and len(item.strip()) > 10:
                    fallback_content.append(item)

            if fallback_content:
                logging.warning("Using fallback transcript parsing")
                qa_pairs = [f"Content: {content}" for content in fallback_content]
            else:
                return {
                    "error": "No interview content found to evaluate",
                    "overall_score": 0,
                    "recommendation": "Unable to evaluate - no content",
                    "detailed_feedback": "No interview content could be extracted for evaluation. This may indicate:\n- The call was not answered\n- Technical issues prevented content recording\n- The interview was terminated before any meaningful interaction\n- Audio quality issues prevented speech recognition\n\nPlease verify the call status, check audio quality, and try again.",
                    "evaluation_timestamp": datetime.now().isoformat(),
                }

        # Create evaluation prompt with transcript
        evaluation_prompt = get_interview_evaluation_prompt(
            name, location, interview_role
        )
        evaluation_prompt += f"\n\nINTERVIEW TRANSCRIPT:\n" + "\n\n".join(qa_pairs)

        # Debug: log the evaluation prompt and transcript
        logging.info(f"Evaluation prompt length: {len(evaluation_prompt)} characters")
        logging.info(f"Transcript Q&A pairs: {len(qa_pairs)}")
        for i, qa in enumerate(qa_pairs):
            logging.info(f"Q&A {i+1}: {qa[:100]}...")

        # Get LLM evaluation with higher token limit
        llm = MistralChatCompletion(system_prompt=evaluation_prompt, max_tokens=1000)

        evaluation_response = llm.get_response([])

        # Debug: log the evaluation response
        logging.info(
            f"Evaluation response length: {len(evaluation_response)} characters"
        )
        logging.info(f"Evaluation response: {evaluation_response[:200]}...")

        # Try to parse structured response more robustly
        try:
            import re

            # Extract score - look for various formats
            score_patterns = [
                r"Overall Score[:\s]*(\d+(?:\.\d+)?)",
                r"Score[:\s]*(\d+(?:\.\d+)?)",
                r"(\d+(?:\.\d+)?)/10",
                r"(\d+(?:\.\d+)?)\s*out of\s*10",
            ]

            overall_score = 5.0  # Default score
            for pattern in score_patterns:
                score_match = re.search(pattern, evaluation_response, re.IGNORECASE)
                if score_match:
                    score = float(score_match.group(1))
                    if 1 <= score <= 10:
                        overall_score = score
                        break

            # Extract recommendation - look for various formats
            rec_patterns = [
                r"Recommendation[:\s]*(Strong Yes|Yes|Maybe|No)",
                r"Recommend[:\s]*(Strong Yes|Yes|Maybe|No)",
                r"(Strong Yes|Yes|Maybe|No)",
            ]

            recommendation = "Maybe"  # Default recommendation
            for pattern in rec_patterns:
                rec_match = re.search(pattern, evaluation_response, re.IGNORECASE)
                if rec_match:
                    recommendation = rec_match.group(1)
                    break

            # Validate the evaluation response
            if len(evaluation_response.strip()) < 100:
                logging.warning(
                    "Evaluation response seems too short, may be incomplete"
                )
                overall_score = 5.0
                recommendation = "Maybe"

        except Exception as parse_error:
            logging.warning(f"Failed to parse evaluation response: {parse_error}")
            overall_score = 5.0
            recommendation = "Maybe"

        # Final validation
        if overall_score < 1 or overall_score > 10:
            overall_score = 5.0
            logging.warning(f"Invalid score {overall_score}, setting to default 5.0")

        if recommendation not in ["Strong Yes", "Yes", "Maybe", "No"]:
            recommendation = "Maybe"
            logging.warning(
                f"Invalid recommendation {recommendation}, setting to default Maybe"
            )

        return {
            "overall_score": overall_score,
            "recommendation": recommendation,
            "detailed_feedback": evaluation_response,
            "evaluation_timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        logging.exception("Error during interview evaluation:")
        return {
            "error": f"Evaluation failed: {str(e)}",
            "overall_score": 0,
            "recommendation": "Unable to evaluate - system error",
            "detailed_feedback": f"An error occurred during evaluation: {str(e)}\n\nThis may be due to:\n- Technical issues with the AI service\n- Invalid or corrupted transcript data\n- System configuration problems\n- Network connectivity issues\n\nPlease try again or contact support if the issue persists.",
            "evaluation_timestamp": datetime.now().isoformat(),
        }


def create_app():
    app = Flask(__name__)

    @app.route("/voice", methods=["POST"])
    def voice():
        resp = VoiceResponse()
        call_sid = request.values.get("CallSid")
        digits = request.values.get("Digits")
        speech = request.values.get("SpeechResult")
        transcript = CALL_TRANSCRIPTS.get(call_sid, [])

        name = request.values.get("UserName") or "User"
        location = request.values.get("UserLocation") or "your location"
        interview_role = request.values.get("InterviewRole") or "the position"

        system_prompt = get_dynamic_interview_prompt(name, location, interview_role)
        greeting = f"Hello {name} from {location}, welcome to your interview for the {interview_role} position. {get_button_controls_message()}"

        if not transcript or not (
            isinstance(transcript[0], dict) and transcript[0].get("name")
        ):
            transcript = [
                {
                    "name": name,
                    "location": location,
                    "interview_role": interview_role,
                    "system_prompt": system_prompt,
                    "greeting": greeting,
                    "last_question": "",
                    "question_count": 0,
                    "current_answer": "",
                }
            ]

        try:
            if digits or speech:
                user_input = speech or digits
                if user_input.strip() == "0":
                    # End interview
                    print(f"\nInterview ended early for Call ID: {call_sid}")
                    print(f"Candidate: {name}")
                    print(f"Position: {interview_role}")
                    print(f"Location: {location}")

                    resp.say(
                        "Thank you for your time. Your interview has been completed and will be reviewed by our team. Goodbye!"
                    )
                    return Response(str(resp), mimetype="text/xml")

                elif user_input.strip() == "2":
                    # Submit the current answer
                    current_answer = (
                        transcript[0].get("current_answer", "")
                        if transcript and isinstance(transcript[0], dict)
                        else ""
                    )
                    if current_answer:
                        # Process the submitted answer
                        transcript.append(current_answer)

                        # Clear current answer and increment question count
                        if transcript and isinstance(transcript[0], dict):
                            transcript[0]["current_answer"] = ""
                            transcript[0]["question_count"] = (
                                transcript[0].get("question_count", 0) + 1
                            )

                        llm = MistralChatCompletion(system_prompt=system_prompt)
                        try:
                            clean_conversation = []
                            for item in transcript[1:]:
                                if not item.startswith("SYSTEM:"):
                                    clean_conversation.append(item)

                            llm_response = llm.get_response(clean_conversation)
                            if transcript and isinstance(transcript[0], dict):
                                transcript[0]["last_question"] = llm_response
                        except Exception:
                            logging.exception("Error during LLM response:")
                            resp.say(
                                "Sorry, there was an error processing your answer. Please try again later. Goodbye!"
                            )
                            return Response(str(resp), mimetype="text/xml")

                        transcript.append(llm_response)
                        CALL_TRANSCRIPTS[call_sid] = transcript
                        gather = Gather(
                            input="dtmf speech",
                            timeout=5,
                            num_digits=1,
                            action="/voice",
                        )
                        gather.say(f"Answer submitted. {llm_response}")
                        resp.append(gather)
                        resp.say("We didn't receive any input. Goodbye!")
                    else:
                        gather = Gather(
                            input="dtmf speech",
                            timeout=5,
                            num_digits=1,
                            action="/voice",
                        )
                        gather.say(
                            "No answer to submit. Please provide your answer first."
                        )
                        resp.append(gather)
                        resp.say("We didn't receive any input. Goodbye!")
                    return Response(str(resp), mimetype="text/xml")

                elif user_input.strip() == "4":
                    # Repeat the last question
                    last_question = (
                        transcript[0].get("last_question", "")
                        if transcript and isinstance(transcript[0], dict)
                        else ""
                    )
                    if last_question:
                        gather = Gather(
                            input="dtmf speech",
                            timeout=5,
                            num_digits=1,
                            action="/voice",
                        )
                        gather.say(f"Let me repeat the question: {last_question}")
                        resp.append(gather)
                        resp.say("We didn't receive any input. Goodbye!")
                    else:
                        gather = Gather(
                            input="dtmf speech",
                            timeout=5,
                            num_digits=1,
                            action="/voice",
                        )
                        gather.say(
                            "There is no previous question to repeat. Please provide your answer or press 8 for controls."
                        )
                        resp.append(gather)
                        resp.say("We didn't receive any input. Goodbye!")
                    return Response(str(resp), mimetype="text/xml")

                elif user_input.strip() == "8":
                    # Repeat button controls
                    gather = Gather(
                        input="dtmf speech", timeout=5, num_digits=1, action="/voice"
                    )
                    gather.say(get_button_controls_message())
                    resp.append(gather)
                    resp.say("We didn't receive any input. Goodbye!")
                    return Response(str(resp), mimetype="text/xml")

                # Regular user response (not a control digit)
                # Store as current answer instead of immediately processing
                if transcript and isinstance(transcript[0], dict):
                    transcript[0]["current_answer"] = user_input

                gather = Gather(
                    input="dtmf speech", timeout=5, num_digits=1, action="/voice"
                )
                gather.say(
                    "Answer received. Press 2 to submit your answer, or continue speaking to add more to your response."
                )
                resp.append(gather)
                resp.say("We didn't receive any input. Goodbye!")
            else:
                if len(transcript) == 1 and isinstance(transcript[0], dict):
                    llm = MistralChatCompletion(system_prompt=system_prompt)
                    try:
                        # Start with an empty conversation to get the first question
                        llm_response = llm.get_response([])

                        # Store the first question as last_question
                        transcript[0]["last_question"] = llm_response
                        transcript[0]["question_count"] = 1
                    except Exception:
                        logging.exception("Error during initial LLM response:")
                        resp.say(
                            "Sorry, there was an error starting your interview. Goodbye!"
                        )
                        return Response(str(resp), mimetype="text/xml")

                    transcript.append(llm_response)
                    CALL_TRANSCRIPTS[call_sid] = transcript
                    gather = Gather(
                        input="dtmf speech", timeout=5, num_digits=1, action="/voice"
                    )
                    gather.say(f"{greeting} {llm_response}")
                    resp.append(gather)
                    resp.say("We didn't receive any input. Goodbye!")
                else:
                    gather = Gather(
                        input="dtmf speech", timeout=5, num_digits=1, action="/voice"
                    )
                    gather.say("Please say something or press a number.")
                    resp.append(gather)
                    resp.say("We didn't receive any input. Goodbye!")
        except Exception as e:
            logging.exception("Unexpected error in /voice endpoint:")
            resp.say(
                "Sorry, an unexpected error occurred. Please try again later. Goodbye!"
            )
        return Response(str(resp), mimetype="text/xml")

    @app.route("/call_end", methods=["POST"])
    def call_end():
        """Handle call end"""
        call_sid = request.values.get("CallSid")
        transcript = CALL_TRANSCRIPTS.get(call_sid, [])

        if not transcript:
            print(f"No transcript found for call {call_sid}")
            return ("", 204)

        try:
            # Get candidate information
            candidate_info = (
                transcript[0] if transcript and isinstance(transcript[0], dict) else {}
            )

            print(f"\nCall ended for Call ID: {call_sid}")
            print(f"Candidate: {candidate_info.get('name', 'Unknown')}")
            print(f"Position: {candidate_info.get('interview_role', 'Unknown')}")
            print(f"Location: {candidate_info.get('location', 'Unknown')}")
            print(f"Timestamp: {request.values.get('Timestamp', 'Unknown')}")
            print(f"Total transcript entries: {len(transcript)}")

            # Generate interview evaluation using LLM
            if len(transcript) > 1:  # Only evaluate if there's actual interview content
                name = candidate_info.get("name", "Unknown")
                location = candidate_info.get("location", "Unknown")
                interview_role = candidate_info.get("interview_role", "Unknown")

                # Check if this was actually a completed interview
                meaningful_content = False
                control_inputs = 0
                short_responses = 0
                total_items = 0

                for item in transcript[1:]:
                    if isinstance(item, str):
                        total_items += 1
                        if len(item.strip()) > 10:
                            meaningful_content = True
                        elif item.strip() in ["0", "2", "4", "6", "8"]:
                            control_inputs += 1
                        elif len(item.strip()) < 3:
                            short_responses += 1

                # Determine the call quality
                if total_items == 0:
                    call_quality = "not answered"
                elif control_inputs > 0 and control_inputs >= total_items * 0.6:
                    call_quality = "mostly control inputs"
                elif short_responses > 0 and short_responses >= total_items * 0.5:
                    call_quality = "mostly short responses"
                elif len(transcript) < 4:  # Less than metadata + 2 items
                    call_quality = "too short"
                elif meaningful_content:
                    call_quality = "good"
                else:
                    call_quality = "poor quality"

                print(f"\nCall quality analysis: {call_quality}")
                print(
                    f"Total items: {total_items}, Control inputs: {control_inputs}, Short responses: {short_responses}"
                )

                if call_quality in ["good"]:
                    print(f"\nGenerating interview evaluation...")
                    evaluation = evaluate_interview_with_llm(
                        transcript, name, location, interview_role
                    )

                    # Store evaluation with transcript
                    transcript[0]["evaluation"] = evaluation
                    CALL_TRANSCRIPTS[call_sid] = transcript

                    print(f"Evaluation completed:")
                    print(f"Overall Score: {evaluation.get('overall_score', 'N/A')}")
                    print(f"Recommendation: {evaluation.get('recommendation', 'N/A')}")
                    if "detailed_feedback" in evaluation:
                        print(
                            f"Detailed feedback generated ({len(evaluation['detailed_feedback'])} characters)"
                        )
                else:
                    print(
                        f"\nCall quality too poor for evaluation - creating diagnostic evaluation"
                    )

                    # Create appropriate diagnostic evaluation based on call quality
                    if call_quality == "not answered":
                        diagnostic_msg = (
                            "Call was not answered or disconnected immediately"
                        )
                        detailed_msg = "This interview could not be evaluated because the call was not answered or was disconnected immediately.\n\nPossible reasons:\n- The candidate did not answer the phone\n- The call was rejected or blocked\n- The phone number was incorrect\n- The call was disconnected before any interaction\n\nPlease verify the phone number and ensure the candidate is available before calling again."
                    elif call_quality == "mostly control inputs":
                        diagnostic_msg = "Call contained mostly control inputs - likely technical issues"
                        detailed_msg = "This interview could not be evaluated because the call contained mostly control inputs (DTMF tones) rather than meaningful conversation.\n\nThis typically indicates:\n- Technical issues with speech recognition\n- Candidate confusion about how to use the system\n- Poor audio quality preventing speech detection\n- System malfunction during the call\n\nPlease check the system configuration and ensure the candidate understands how to use the interview controls."
                    elif call_quality == "mostly short responses":
                        diagnostic_msg = "Call contained mostly short responses - insufficient content"
                        detailed_msg = "This interview could not be evaluated because the responses were too short to provide meaningful assessment.\n\nThis usually happens when:\n- The candidate gave very brief answers\n- There were audio quality issues\n- The candidate was not comfortable speaking\n- The call was too rushed\n\nPlease ensure the candidate provides detailed responses and the audio quality is good before proceeding with the interview."
                    elif call_quality == "too short":
                        diagnostic_msg = "Call was too short for meaningful evaluation"
                        detailed_msg = "This interview could not be evaluated because it was too short to provide a meaningful assessment.\n\nFor proper evaluation, we need:\n- At least 2 complete question-answer pairs\n- Sufficient detail in responses\n- Enough content to assess multiple criteria\n\nCurrent content: Only {total_items} item(s) recorded\n\nPlease ensure the candidate completes a full interview with multiple questions before evaluation."
                    else:
                        diagnostic_msg = "Call quality too poor for evaluation"
                        detailed_msg = "This interview could not be evaluated due to poor call quality.\n\nIssues detected:\n- Total items: {total_items}\n- Control inputs: {control_inputs}\n- Short responses: {short_responses}\n- Meaningful content: {'Yes' if meaningful_content else 'No'}\n\nPlease ensure good audio quality and that the candidate completes a proper interview before evaluation."

                    placeholder_evaluation = {
                        "overall_score": 0,
                        "recommendation": f"Unable to evaluate - {call_quality}",
                        "detailed_feedback": detailed_msg,
                        "evaluation_timestamp": datetime.now().isoformat(),
                    }

                    transcript[0]["evaluation"] = placeholder_evaluation
                    CALL_TRANSCRIPTS[call_sid] = transcript

                    print(f"Diagnostic evaluation created for {call_quality} call")

        except Exception as e:
            logging.exception(f"Error processing call end for call {call_sid}:")
            print(f"Failed to process call end for call {call_sid}: {str(e)}")

        # Clean up transcript from memory but store evaluation
        if call_sid in CALL_TRANSCRIPTS:
            transcript = CALL_TRANSCRIPTS[call_sid]
            if (
                transcript
                and isinstance(transcript[0], dict)
                and "evaluation" in transcript[0]
            ):
                # Store evaluation before cleanup
                INTERVIEW_EVALUATIONS[call_sid] = transcript[0]["evaluation"]
                print(f"Evaluation stored for Call ID: {call_sid}")

            del CALL_TRANSCRIPTS[call_sid]

        return ("", 204)

    @app.route("/get_transcript/<call_sid>", methods=["GET"])
    def get_transcript(call_sid):
        """Get transcript for a specific call"""
        if call_sid not in CALL_TRANSCRIPTS:
            return {"error": "Transcript not found"}, 404

        transcript = CALL_TRANSCRIPTS[call_sid]
        candidate_info = (
            transcript[0] if transcript and isinstance(transcript[0], dict) else {}
        )

        return {
            "call_sid": call_sid,
            "candidate": candidate_info.get("name", "Unknown"),
            "role": candidate_info.get("interview_role", "Unknown"),
            "location": candidate_info.get("location", "Unknown"),
            "transcript": transcript,
        }

    @app.route("/get_evaluation/<call_sid>", methods=["GET"])
    def get_evaluation(call_sid):
        """Get interview evaluation for a specific call"""
        if call_sid not in INTERVIEW_EVALUATIONS:
            return {"error": "Evaluation not found"}, 404

        evaluation = INTERVIEW_EVALUATIONS[call_sid]
        return {"call_sid": call_sid, "evaluation": evaluation}

    @app.route("/get_all_evaluations", methods=["GET"])
    def get_all_evaluations():
        """Get all stored interview evaluations"""
        return {
            "evaluations": INTERVIEW_EVALUATIONS,
            "total_count": len(INTERVIEW_EVALUATIONS),
        }

    @app.route("/start_call", methods=["POST"])
    def start_call_api():
        data = request.get_json() or {}
        # Debug logging
        logging.error(f"Received data: {json.dumps(data, indent=2)}")
        logging.error(f"Request headers: {dict(request.headers)}")

        # Get required fields
        account_sid = (
            data.get("account_sid") or os.environ.get("TWILIO_ACCOUNT_SID") or ""
        ).strip()
        auth_token = (
            data.get("auth_token") or os.environ.get("TWILIO_AUTH_TOKEN") or ""
        ).strip()
        from_number = (
            data.get("from_number") or os.environ.get("TWILIO_PHONE_NUMBER") or ""
        ).strip()
        to_number = (
            data.get("to_number") or os.environ.get("TO_PHONE_NUMBER") or ""
        ).strip()

        # For public_url, first try data, then env var, then request origin
        public_url = data.get("public_url", "").strip()
        if not public_url:
            public_url = os.environ.get("PUBLIC_URL", "").strip()
        if not public_url:
            # Use request origin as fallback
            public_url = request.headers.get("Origin", "http://127.0.0.1:5000")

        public_url = public_url.rstrip("/")

        # Check non-URL required fields
        missing = []
        for field, value in [
            ("account_sid", account_sid),
            ("auth_token", auth_token),
            ("from_number", from_number),
            ("to_number", to_number),
        ]:
            if not value:
                missing.append(field)

        if missing:
            return {"error": f"Missing required fields: {', '.join(missing)}"}, 400

        # Get optional fields
        name = (data.get("name") or "User").strip()
        location = (data.get("location") or "your location").strip()
        interview_role = (data.get("interview_role") or "the position").strip()

        try:
            client = Client(account_sid, auth_token)
            webhook_url = f"{public_url}/voice?UserName={quote(name)}&UserLocation={quote(location)}&InterviewRole={quote(interview_role)}"
            call = client.calls.create(
                to=to_number,
                from_=from_number,
                url=webhook_url,
                status_callback=f"{public_url}/call_end",
                status_callback_event=[
                    "completed",
                    "busy",
                    "no-answer",
                    "canceled",
                    "failed",
                ],
            )
            return {"call_sid": call.sid}
        except Exception as e:
            return {"error": str(e)}, 500

    @app.route("/")
    def index():
        return app.send_static_file("index.html")

    return app


def start_call(
    account_sid=None, auth_token=None, from_number=None, to_number=None, public_url=None
):
    account_sid = (account_sid or os.environ.get("TWILIO_ACCOUNT_SID") or "").strip()
    auth_token = (auth_token or os.environ.get("TWILIO_AUTH_TOKEN") or "").strip()
    from_number = (from_number or os.environ.get("TWILIO_PHONE_NUMBER") or "").strip()
    to_number = (to_number or os.environ.get("TO_PHONE_NUMBER") or "").strip()
    public_url = (public_url or os.environ.get("PUBLIC_URL") or "").rstrip("/")
    missing = []
    for var, val in [
        ("TWILIO_ACCOUNT_SID", account_sid),
        ("TWILIO_AUTH_TOKEN", auth_token),
        ("TWILIO_PHONE_NUMBER", from_number),
        ("TO_PHONE_NUMBER", to_number),
        ("PUBLIC_URL", public_url),
    ]:
        if not val:
            missing.append(var)
    if missing:
        print(f"Missing required environment variables: {', '.join(missing)}")
        return
    client = Client(account_sid, auth_token)
    try:
        call = client.calls.create(
            url=f"{public_url}/voice",
            to=to_number,
            from_=from_number,
            status_callback=f"{public_url}/call_end",
            status_callback_event=[
                "completed",
                "busy",
                "no-answer",
                "canceled",
                "failed",
            ],
        )
        print(f"Call initiated: {call.sid}")
    except Exception as e:
        print(f"Error initiating call: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--call", action="store_true", help="Initiate a call")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    if args.call:
        start_call()
    else:
        app = create_app()
        app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
