/*
file: tests/nimony/virtual_nodes.c

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Test-only MPI interposition. Four processes on one machine are presented
// to QrEmiX as two shared domains with interleaved, reversed member ranks.
#include <mpi.h>
int MPI_Comm_split_type(MPI_Comm comm,int type,int key,MPI_Info info,MPI_Comm* result) {
  if(type!=MPI_COMM_TYPE_SHARED) return PMPI_Comm_split_type(comm,type,key,info,result);
  int size,rank; PMPI_Comm_size(comm,&size); PMPI_Comm_rank(comm,&rank);
  if(size!=4) return MPI_ERR_SIZE;
  return PMPI_Comm_split(comm,rank%2,-key,result);
}
