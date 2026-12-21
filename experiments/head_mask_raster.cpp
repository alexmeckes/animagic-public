#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void raster(const double* v,const int* faces,const int* labels,int nf,int w,int h,unsigned char* out){
 std::vector<double> depth(w*h,1e30); std::fill(out,out+w*h,0);
 for(int t=0;t<nf;++t){
  const double *a=v+3*faces[3*t],*b=v+3*faces[3*t+1],*c=v+3*faces[3*t+2];
  if(a[2]<=0||b[2]<=0||c[2]<=0)continue;
  double den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(std::abs(den)<1e-10)continue;
  int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]}))),x1=std::min(w-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
  int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]}))),y1=std::min(h-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
  for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
   double u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den;
   double q=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den,r=1-u-q;
   if(u<0||q<0||r<0)continue;double z=1/(u/a[2]+q/b[2]+r/c[2]);int i=y*w+x;
   if(z<depth[i]){depth[i]=z;out[i]=(unsigned char)labels[t];}
  }
 }
}
