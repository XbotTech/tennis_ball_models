from pt_eval import *
def weights(tag):
 if tag.startswith('v'):return Path('jobs/temporal/weights')/(tag[1:]+'.pt')
 return Path('jobs/clean/weights')/(tag+'.pt')
def run():
 device=os.getenv('DEVICE','cuda')
 if device=='cuda':torch.cuda.set_per_process_memory_fraction(.16)
 x=torch.from_numpy(inputs()).to(device)
 for tag in sys.argv[1:]:
  raw=pt(weights(tag),x,device)
  np.save(tag+'.npy',raw)
  report(tag,[unpack(a,y)for a,y in zip(val,raw)])
  raw=pt(weights(tag),x.flip(3),device)
  np.save(tag+'_flip.npy',raw)
if __name__=='__main__':run()
