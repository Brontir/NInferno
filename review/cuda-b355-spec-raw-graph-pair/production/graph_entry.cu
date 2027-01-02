#define main repository_parts_main
#include "test_decode_graph_parts.cu"
#undef main
int auxiliary();
int main(){const int ret=repository_parts_main();return ret?ret:auxiliary();}
