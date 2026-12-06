from io import BytesIO
from pathlib import Path
from time import perf_counter
import hashlib

import numpy as np
import streamlit as st
from PIL import Image
from focusfuse.device import device
from focusfuse.data import read
from focusfuse.inference import fuse, load

st.set_page_config(page_title="FocusFuse Studio", page_icon="◉", layout="wide")
st.markdown("<style>h1{letter-spacing:-.06em;font-size:clamp(3rem,7vw,6rem)!important;line-height:1!important}h2{letter-spacing:-.04em}</style>", unsafe_allow_html=True)
st.title("FocusFuse Studio")
st.write("Combine near and far focus into one full-resolution image. Use aligned exposures of a static scene.")
with st.sidebar:
    st.header("Fusion controls")
    source = st.radio("Image pair", ["Alpine study", "Upload photographs"])
    ck = Path("runs/best.pt")
    methods = ["Local sharpness", "Average"] + (["FusionNet"] if ck.is_file() else [])
    method = st.selectbox("Fusion method", methods)
    if not ck.exists():
        st.caption("Add trained weights at runs/best.pt to enable FusionNet.")
    go = st.button("Fuse images", type="primary", use_container_width=True)
inputs = ["assets/near.png","assets/far.png"]
if source.startswith("Upload"):
    inputs = [col.file_uploader(label, type=["png","jpg","jpeg","webp"]) for col,label in zip(st.columns(2),["Near-focus image","Far-focus image"])]
    if any(item is None for item in inputs):
        st.info("Choose both photographs to preview the pair.")
        st.stop()
try:
    a,b = map(read, inputs)
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("An image could not be decoded. Choose a valid PNG, JPEG or WebP.")
    st.stop()
for col,im,label in zip(st.columns(2),[a,b],["A  ·  Near focus","B  ·  Far focus"]):
    col.image(im, caption=label, use_container_width=True)
if a.shape != b.shape:
    st.error("The dimensions differ. Align and crop both photographs to the same size.")
    st.stop()

@st.cache_resource
def network(path, identity):
    return load(path)

identity = hashlib.sha256(ck.read_bytes()).hexdigest() if method == "FusionNet" else ""
key = (method,identity,a.shape,hashlib.sha256(a.tobytes()+b.tobytes()).digest())
if go:
    model = network(str(ck),identity) if identity else None
    start = perf_counter()
    out,mask = fuse(a,b,method,model)
    st.session_state.result = key,out,mask,perf_counter()-start
if "result" in st.session_state and st.session_state.result[0] == key:
    _,out,mask,seconds = st.session_state.result
    h,w = mask.shape
    st.header("Fused image")
    st.caption(f"{method}  ·  {w} × {h} px  ·  {seconds*1000:.0f} ms on {device().upper() if identity else 'CPU'}  {identity[:12]}")
    st.image(out,use_container_width=True)
    detail,weights = st.tabs(["Detail comparison","Focus weights"])
    with detail:
        x = st.slider("Horizontal position (%)",0,100,50)
        y = st.slider("Vertical position (%)",0,100,50)
        side = min(128,h,w)
        i,j = (h-side)*y//100,(w-side)*x//100
        for col,im,label in zip(st.columns(3),[a,b,out],["Near","Far","Fused"]):
            col.image(im[i:i+side,j:j+side],caption=label,use_container_width=True)
    with weights:
        st.image(.55*out+.45*np.stack([mask,1-mask,np.zeros_like(mask)],-1),caption="Red favors input A · Green favors input B",use_container_width=True)
    buf = BytesIO()
    Image.fromarray(np.uint8(np.round(out.clip(0,1)*255))).save(buf,"PNG")
    st.download_button("Download full-resolution PNG",buf.getvalue(),"focusfuse.png","image/png")
