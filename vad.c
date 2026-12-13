#include <stdio.h>
#include <stdlib.h>
#include <whisper.h>
int main(int argc,char **argv){
 if(argc!=2)return 1;
 int n=0,cap=16000*60*30;
 float *x=malloc(sizeof(float)*cap);
 if(!x)return 2;
 n=fread(x,sizeof(float),cap,stdin);
 if(!n||n==cap)return 3;
 struct whisper_vad_context_params c=whisper_vad_default_context_params();
 c.use_gpu=false;c.n_threads=2;
 struct whisper_vad_context *v=whisper_vad_init_from_file_with_params(argv[1],c);
 if(!v)return 4;
 whisper_vad_params p=whisper_vad_default_params();
 p.min_silence_duration_ms=300;p.min_speech_duration_ms=128;p.speech_pad_ms=32;
 struct whisper_vad_segments *s=whisper_vad_segments_from_samples(v,p,x,n);
 if(!s)return 5;
 for(int i=0;i<whisper_vad_segments_n_segments(s);i++)
  printf("%.3f %.3f\n",whisper_vad_segments_get_segment_t0(s,i)/100,whisper_vad_segments_get_segment_t1(s,i)/100);
 whisper_vad_free_segments(s);whisper_vad_free(v);free(x);
}
