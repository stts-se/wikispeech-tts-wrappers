# For usage info, se README.md

import os, sys
import threading

from argparse import Namespace
import json

# Imports from this repo
import config

scriptdir = os.path.dirname(os.path.realpath(__file__))
parentdir = os.path.dirname(scriptdir)
sys.path.insert(0, parentdir)
from common import release, log

# Other imports
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel # data models for post requests
from dotenv import load_dotenv

load_dotenv()

input_types = ['text','phonemes','mixed']
return_types = ['json','wav']

global_cfg = None

# Synthesis endpoints are plain `def` so FastAPI runs them in its thread pool
# instead of blocking the event loop. Model inference and phonemizers (espeak in
# particular) are not safe to share between threads, so inference is serialized
# with a global lock. Voice loading has its own lock so concurrent first requests
# don't load the same voice twice.
inference_lock = threading.Lock()
load_lock = threading.Lock()

def ensure_loaded(v):
    """Load voice v if needed. Returns True if it was loaded by this call."""
    if v.loaded:
        return False
    with load_lock:
        if v.loaded:
            return False
        v.load(global_cfg.model_paths)
        return True

def output_params(**kwargs):
    return Namespace(save_mel = global_cfg.save_mel,
                     save_latest = global_cfg.save_latest,
                     **kwargs)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global global_cfg, vInfo
    json_config_path = os.getenv("MATCHA_CONFIG") # Reads from .env file passed to uvicorn
    if not json_config_path:
        raise RuntimeError("Config not provided. Start server with --env-file with a MATCHA_CONFIG variable pointing to the json config file (e.g. sample_config.env)")
    global_cfg = config.load_config(json_config_path)
    startedAt = release.genStartedAtString()
    vInfo = release.versionInfo("matcha",startedAt)
    from os import walk
    f = []
    matchaVersion = None
    matchaVersionFile = os.path.join(scriptdir,".venv/lib/python3.10/site-packages/matcha/VERSION")
    if os.path.isfile(matchaVersionFile):
        with open(matchaVersionFile, 'r') as file:
            matchaVersion = "TTS engine installed from release package " + file.read().strip()
    else:
        matchaVersion = "TTS engine installed from source"
    if len(vInfo) > 0:
        vInfo.insert(len(vInfo)-2, matchaVersion)
    else:
        vInfo.append(matchaVersion)
    for v in global_cfg.voices:
        global_cfg.voices[v].validate(fail_on_error=False)

    app.mount("/static", StaticFiles(directory=global_cfg.output_path), name="static")
    # ->  http://127.0.0.1:8000/static/FILENAME.wav    

    yield

app = FastAPI(lifespan=lifespan,swagger_ui_parameters={"tryItOutEnabled": True})

# TODO: API-call to show valid symbols

@app.get("/synthesize/sv_vc_m2m")
def synthesize_sv_vc_m2m(input_type: str = 'mixed',
                                     input: str = "så här skickar man in [[bl°and`ad]] input till en manlig röst",
                                     speaking_rate: float = None):
    return synthesize_as_get(voice = 'sv_vc_m2m',
                                   speaking_rate = speaking_rate,
                                   input_type = input_type,
                                   input = input)

@app.get("/synthesize/sv_vc_m2f")
def synthesize_sv_vc_m2f(input_type: str = 'mixed',
                               input: str = "så här skickar man in [[bl°and`ad]] input till en kvinnlig röst",
                               speaking_rate: float = None):
    return synthesize_as_get(voice = 'sv_vc_m2f',
                                   speaking_rate = speaking_rate,
                                   input_type = input_type,
                                   input = input)

@app.get("/synthesize/en_us_vctk")
def synthesize_en_us_vctk(input_type: str = 'phonemes',
                                input: str = "ðɛɹ mˈʌst biː ɐn ˈeɪndʒəl",
                                speaking_rate: float = None,
                                speaker_id: int = 4):
    return synthesize_as_get(voice = 'en_us_vctk',
                            input_type = input_type,
                            speaking_rate = speaking_rate,
                            input = input,
                            speaker_id = speaker_id)

@app.get("/synthesize/en_us_ljspeech")
def synthesize_en_us_ljspeech(input_type: str = 'text',
                                    input: str = "are you an angel",
                                    speaking_rate: float = None):
    return synthesize_as_get(voice = 'en_us_ljspeech',
                            input_type = input_type,
                            speaking_rate = speaking_rate,
                            input = input)
       
@app.get("/load")
def load(voice: str):
    for k,v in global_cfg.voices.items():
        if v.name == voice:
            if ensure_loaded(v):
                return f"Loaded voice {v.name}"
            else:
                return f"Voice {v.name} is already loaded"
    return f"No such voice: {voice}"

@app.get("/load_all")
def load_all():
    res = {
        "loaded": [],
        "already_loaded": []        
    }
    for k,v in global_cfg.voices.items():
        if ensure_loaded(v):
            res["loaded"].append(v.name)
        else:
            res["already_loaded"].append(v.name)
    return res

@app.get("/voices")
async def voices():
    res = []
    for k,v in global_cfg.voices.items():
        res.append(v.as_json())
    return res

@app.get("/symbol_set")
async def symbols_set(voice: str):
    for k,v in global_cfg.voices.items():
        if v.name == voice:
            return {
                "symbols": "".join(v.symbols),
            }
    msg = f"No such voice: {voice}"
    raise HTTPException(status_code=404, detail=msg)
    

class SynthRequest(BaseModel):
    voice: str = "sv_se_nst_female1"
    input_type: str = "tokens"
    input: list = [
        [
            { "orth": "jag" },
            { "orth": "testar" },
            { "orth": "matcha" },
            { "orth": "med", "phonemes": "mˈEd" },
            { "orth": "post", "phonemes": "pˈəʊst" },
            { "orth": "request", "phonemes": "rɪkwˈest" },
        ],
    ]
    speaking_rate: float = -1
    speaker_id: int = -1
    return_type: str = 'json'

@app.post("/synthesize")
def synthesize_as_post(request: SynthRequest):
    log.debug(f"matcha_server.synthesize_as_post with input {request}")
    if request.voice not in global_cfg.voices:
        msg = f"No such voice: {request.voice}"
        log.error(msg)
        raise HTTPException(status_code=404, detail=msg)

    voice = global_cfg.voices[request.voice]
    if not voice.enabled:
        msg = f"Voice not enabled: {request.voice}"
        log.error(msg)
        raise HTTPException(status_code=404, detail=msg)
    
    log.debug(f"synthesize input: {request}")

    # remap default values from json
    if request.speaking_rate <= 0:
        request.speaking_rate = None
    if request.speaker_id < 0:
        request.speaker_id = None

    # TODO: also pass temperature and steps/n_timesteps here
    # NB: voice.py reads the speaker from params.speaker
    params = output_params(
        speaking_rate = request.speaking_rate,
        speaker = request.speaker_id,
    )
    if not voice.loaded:
        try:
            ensure_loaded(voice)
        except Exception as e:
            log.error(f"Matcha error: {e}")
            raise HTTPException(status_code=500, detail=f"Couldn't load voice {request.voice}, see server log for details")
    try:
        with inference_lock:
            res = voice.synthesize_all(request.input, request.input_type, global_cfg.output_path, params)
    except RuntimeError as e:
        log.error(f"Matcha error: {e}")
        raise HTTPException(status_code=500, detail=f"Couldn't synthesize for voice {request.voice}, see server log for details")

        

    # return type
    if request.return_type == 'json':
        return res
    elif request.return_type == 'wav':
        if len(res) == 1:
            f = res[0]['audio']
            full_path = os.path.join(global_cfg.output_path, f)
            return FileResponse(full_path, filename=os.path.basename(f), media_type="audio/wav")
        else:
            msg = f"Cannot use return type {request.return_type} for multiple output objects. Try json instead."
            log.error(msg)
            raise HTTPException(status_code=400, detail=msg)
    else:
        msg = f"Invalid return type: '{request.return_type}'. Use one of the following: {return_types}"
        log.error(msg)
        raise HTTPException(status_code=400, detail=msg)



@app.get("/synthesize")
def synthesize_as_get(voice: str = 'sv_se_nst_female1',
                            input_type: str = 'text',
                            input: str="Vi testar talsyntes och det är kul.",
                            #input: str = "viː tˈɛstar tˈɑːlsyntˌeːs",
                            speaking_rate: float = None,
                            speaker_id: int = None,
                            return_type: str = 'json'):
    if voice not in global_cfg.voices:
        msg = f"No such voice: {voice}"
        log.error(msg)
        raise HTTPException(status_code=404, detail=msg)

    if not global_cfg.voices[voice].enabled:
        msg = f"Voice not enabled: {voice}"
        log.error(msg)
        raise HTTPException(status_code=404, detail=msg)

    log.debug(f"synthesize input: {input}")
    
    import re
    input = input.strip()
    input = re.sub("  +"," ",input)
    inputs = [input]#re.split(r" *[.!?]+(?: +|$)", input)
    while "" in inputs:
        inputs.remove("")
    params = output_params(
        speaking_rate = speaking_rate,
        speaker = speaker_id,
    )
    if input_type not in input_types:
        msg = f"Invalid input type: '{input_type}'. Use one of the following: {input_types}"
        log.error(msg)
        raise HTTPException(status_code=400, detail=msg)
    v = global_cfg.voices[voice]
    if not v.loaded:
        try:
            ensure_loaded(v)
        except Exception as e:
            log.error(f"Matcha error: {e}")
            raise HTTPException(status_code=500, detail=f"Couldn't load voice {voice}, see server log for details")
    try:
        with inference_lock:
            res = v.synthesize_all(inputs, input_type, global_cfg.output_path, params)
    except RuntimeError as e:
        log.error(f"Matcha error: {e}")
        raise HTTPException(status_code=500, detail=f"Couldn't synthesize for voice {voice}, see server log for details")
        

    # return type
    if return_type == 'json':
        return res
    elif return_type == 'wav':
        if len(res) == 1:
            f = res[0]['audio']
            full_path = os.path.join(global_cfg.output_path, f)
            return FileResponse(full_path, filename=os.path.basename(f), media_type="audio/wav")
        else:
            msg = f"Cannot use return type {return_type} for multiple output objects. Try json instead."
            log.error(msg)
            raise HTTPException(status_code=400, detail=msg)
    else:
        msg = f"Invalid return type: '{return_type}'. Use one of the following: {return_types}"
        log.error(msg)
        raise HTTPException(status_code=400, detail=msg)

@app.get("/ping")
async def ping():
    return HTMLResponse(content="matcha", media_type="text")


@app.get('/version')
def version():
    resp = HTMLResponse("\n".join(vInfo), media_type="text")
    resp.headers["Content-type"] = "text/plain"
    return resp
