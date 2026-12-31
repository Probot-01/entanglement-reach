/* Exact simulation of the gate, up to 12 qubits, with gradients (adjoint method). Block of K qubits, L layers.
   mode 0: RY(input) RZ(ph) RY(th), then a closed CNOT ring (the paper's gate).  mode 1: same with an open CNOT chain.
   mode 2 (second design): RY(input), then CZ between all pairs of the block, then RZ(ph) RY(th). K=1 is the same circuit in all modes. */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define V 16
#define NQ 12
#define NL 4
typedef float v[V];
static inline void ry(v*restrict r,v*restrict m,int d,int s,const float*restrict c,const float*restrict n){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++){for(int k=0;k<V;k++){float x=r[b][k],y=r[b+s][k],p=m[b][k],q=m[b+s][k];r[b][k]=c[k]*x-n[k]*y;r[b+s][k]=n[k]*x+c[k]*y;m[b][k]=c[k]*p-n[k]*q;m[b+s][k]=n[k]*p+c[k]*q;}}}
static inline void rz(v*restrict r,v*restrict m,int d,int s,float c,float n){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++){float x=r[b][k],y=m[b][k];r[b][k]=c*x+n*y;m[b][k]=c*y-n*x;x=r[b+s][k];y=m[b+s][k];r[b+s][k]=c*x-n*y;m[b+s][k]=c*y+n*x;}}
static inline void cnot(v*restrict r,v*restrict m,int d,int c,int t){v z;for(int i=0;i<d;i++)if((i&c)&&!(i&t)){memcpy(z,r[i],sizeof z);memcpy(r[i],r[i|t],sizeof z);memcpy(r[i|t],z,sizeof z);memcpy(z,m[i],sizeof z);memcpy(m[i],m[i|t],sizeof z);memcpy(m[i|t],z,sizeof z);}}
static inline void czall(v*restrict r,v*restrict m,int d){for(int i=0;i<d;i++){int p=__builtin_popcount(i);if((p*(p-1)/2)&1)for(int k=0;k<V;k++){r[i][k]=-r[i][k];m[i][k]=-m[i][k];}}}
static inline void gy(v*restrict lr,v*restrict lm,v*restrict r,v*restrict m,int d,int s,float*restrict g){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++)g[k]+=lr[b+s][k]*r[b][k]-lr[b][k]*r[b+s][k]+lm[b+s][k]*m[b][k]-lm[b][k]*m[b+s][k];}
static inline void gz(v*restrict lr,v*restrict lm,v*restrict r,v*restrict m,int d,int s,float*restrict g){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++)g[k]+=lr[b][k]*m[b][k]-lm[b][k]*r[b][k]-lr[b+s][k]*m[b+s][k]+lm[b+s][k]*r[b+s][k];}

/* RY(u) RZ(ph) RY(th) as one 2x2 matrix per sample; inv=1 applies the inverse */
static inline void u3(v*restrict r,v*restrict m,int d,int s,const float*restrict cu,const float*restrict su,float cz,float sz,float ct,float st,int inv){
 float A[V],B[V],C[V],E[V],F[V],G[V],H[V],I[V];
 for(int k=0;k<V;k++){float a=cz*(ct*cu[k]-st*su[k]),b=-sz*(ct*cu[k]+st*su[k]),c=-cz*(ct*su[k]+st*cu[k]),e=sz*(ct*su[k]-st*cu[k]),f=cz*(st*cu[k]+ct*su[k]),g=-sz*(st*cu[k]-ct*su[k]),h=cz*(ct*cu[k]-st*su[k]),i=sz*(st*su[k]+ct*cu[k]);
  if(!inv){A[k]=a;B[k]=b;C[k]=c;E[k]=e;F[k]=f;G[k]=g;H[k]=h;I[k]=i;}else{A[k]=a;B[k]=-b;C[k]=f;E[k]=-g;F[k]=c;G[k]=-e;H[k]=h;I[k]=-i;}}
 for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++){float x=r[b][k],y=m[b][k],p=r[b+s][k],q=m[b+s][k];
  r[b][k]=A[k]*x-B[k]*y+C[k]*p-E[k]*q;m[b][k]=A[k]*y+B[k]*x+C[k]*q+E[k]*p;r[b+s][k]=F[k]*x-G[k]*y+H[k]*p-I[k]*q;m[b+s][k]=F[k]*y+G[k]*x+H[k]*q+I[k]*p;}}
static inline void gall(v*restrict lr,v*restrict lm,v*restrict r,v*restrict m,int d,int s,float*restrict X,float*restrict Y,float*restrict Z){for(int a=0;a<d;a+=2*s)for(int b=a;b<a+s;b++)for(int k=0;k<V;k++){float r0=r[b][k],m0=m[b][k],r1=r[b+s][k],m1=m[b+s][k],a0=lr[b][k],b0=lm[b][k],a1=lr[b+s][k],b1=lm[b+s][k];
 X[k]+=a0*m1-b0*r1+a1*m0-b1*r0;Y[k]+=a1*r0-a0*r1+b1*m0-b0*m1;Z[k]+=a0*m0-b0*r0-a1*m1+b1*r1;}}
void run2(int R,int B,int L,int N,int K,int mode,const float*u,const float*ph,const float*th,float*z,const float*G,float*du,float*dph,float*dth){
 int D=1<<K,ring=mode==0?(K>2?K:K-1):K-1; v*r=aligned_alloc(64,sizeof(v)*D*4),*m=r+D,*lr=m+D,*lm=lr+D; float cu[NL][NQ][V],su[NL][NQ][V],cz[NL][NQ],sz[NL][NQ],ct[NL][NQ][V],st[NL][NQ][V],ns[V];
 #define BIT(q) (1<<(K-1-(q)))
 for(int R0=0;R0<R;R0++)for(int j=0;j<N/K;j++){
  for(int l=0;l<L;l++)for(int q=0;q<K;q++){int e=R0*L*N+l*N+j*K+q;cz[l][q]=cosf(ph[e]/2);sz[l][q]=sinf(ph[e]/2);float a=cosf(th[e]/2),b=sinf(th[e]/2);for(int k=0;k<V;k++)ct[l][q][k]=a,st[l][q][k]=b;}
  for(int b0=0;b0<B;b0+=V){int w=B-b0<V?B-b0:V;
   for(int l=0;l<L;l++)for(int q=0;q<K;q++)for(int k=0;k<V;k++){float a=k<w?u[(((long)R0*B+b0+k)*L+l)*N+j*K+q]/2:0;cu[l][q][k]=cosf(a);su[l][q][k]=sinf(a);}
   memset(r,0,sizeof(v)*D*2);for(int k=0;k<V;k++)r[0][k]=1;
   for(int l=0;l<L;l++){
    if(mode<2){for(int q=0;q<K;q++){int s=BIT(q);u3(r,m,D,s,cu[l][q],su[l][q],cz[l][q],sz[l][q],ct[l][q][0],st[l][q][0],0);}for(int q=0;q<ring;q++)cnot(r,m,D,BIT(q),BIT((q+1)%K));}
    else{for(int q=0;q<K;q++)ry(r,m,D,BIT(q),cu[l][q],su[l][q]);czall(r,m,D);for(int q=0;q<K;q++){rz(r,m,D,BIT(q),cz[l][q],sz[l][q]);ry(r,m,D,BIT(q),ct[l][q],st[l][q]);}}}
   for(int q=0;q<K;q++){int s=BIT(q);float o[V]={0};for(int i=0;i<D;i++){float g=(i&s)?-1:1;for(int k=0;k<V;k++)o[k]+=g*(r[i][k]*r[i][k]+m[i][k]*m[i][k]);}for(int k=0;k<w;k++)z[((long)R0*B+b0+k)*N+j*K+q]=o[k];}
   if(!G)continue;
   for(int i=0;i<D;i++){float c[V]={0};for(int q=0;q<K;q++){float g=(i&BIT(q))?-1:1;for(int k=0;k<w;k++)c[k]+=g*G[((long)R0*B+b0+k)*N+j*K+q];}for(int k=0;k<V;k++)lr[i][k]=c[k]*r[i][k],lm[i][k]=c[k]*m[i][k];}
   #define UT(q) {int s=BIT(q),e=R0*L*N+l*N+j*K+q;float g[V]={0};gy(lr,lm,r,m,D,s,g);for(int k=0;k<w;k++)dth[e]+=g[k];for(int k=0;k<V;k++)ns[k]=-st[l][q][k];ry(r,m,D,s,ct[l][q],ns);ry(lr,lm,D,s,ct[l][q],ns);memset(g,0,sizeof g);gz(lr,lm,r,m,D,s,g);for(int k=0;k<w;k++)dph[e]+=g[k];rz(r,m,D,s,cz[l][q],-sz[l][q]);rz(lr,lm,D,s,cz[l][q],-sz[l][q]);}
   #define UU(q) {int s=BIT(q);float g[V]={0};gy(lr,lm,r,m,D,s,g);for(int k=0;k<w;k++)du[(((long)R0*B+b0+k)*L+l)*N+j*K+q]=g[k];for(int k=0;k<V;k++)ns[k]=-su[l][q][k];ry(r,m,D,s,cu[l][q],ns);ry(lr,lm,D,s,cu[l][q],ns);}
   for(int l=L-1;l>=0;l--){
    if(mode<2){for(int q=ring-1;q>=0;q--){int c=BIT(q),t=BIT((q+1)%K);cnot(r,m,D,c,t);cnot(lr,lm,D,c,t);}for(int q=K-1;q>=0;q--){int s=BIT(q),e=R0*L*N+l*N+j*K+q;float X[V]={0},Y[V]={0},Z[V]={0};gall(lr,lm,r,m,D,s,X,Y,Z);float c=ct[l][q][0],n=st[l][q][0],C=c*c-n*n,S=2*c*n,f=cz[l][q],g=sz[l][q],F=f*f-g*g,H=2*f*g;
      for(int k=0;k<w;k++){dth[e]+=Y[k];dph[e]+=C*Z[k]+S*X[k];du[(((long)R0*B+b0+k)*L+l)*N+j*K+q]=F*Y[k]-H*(C*X[k]-S*Z[k]);}
      u3(r,m,D,s,cu[l][q],su[l][q],cz[l][q],sz[l][q],c,n,1);u3(lr,lm,D,s,cu[l][q],su[l][q],cz[l][q],sz[l][q],c,n,1);}}
    else{for(int q=K-1;q>=0;q--)UT(q)czall(r,m,D);czall(lr,lm,D);for(int q=K-1;q>=0;q--)UU(q)}}
  }}free(r);}
