document.querySelectorAll('table').forEach(function(table){
  table.querySelectorAll('th').forEach(function(th, col){
    th.addEventListener('click', function(){
      var body = table.tBodies[0], rows = Array.from(body.rows);
      var numeric = th.dataset.type === 'num', asc = th.dataset.dir !== 'asc';
      table.querySelectorAll('th').forEach(function(h){ h.dataset.dir = ''; });
      th.dataset.dir = asc ? 'asc' : 'desc';
      rows.sort(function(a, b){
        var x = a.cells[col].innerText.replace(/[,%x]/g, ''), y = b.cells[col].innerText.replace(/[,%x]/g, '');
        if (numeric){ x = parseFloat(x); y = parseFloat(y); if (isNaN(x)) x = -1e18; if (isNaN(y)) y = -1e18; }
        return (x < y ? -1 : x > y ? 1 : 0) * (asc ? 1 : -1);
      });
      rows.forEach(function(r){ body.appendChild(r); });
    });
  });
});
function download(id, name, type){
  var text = document.getElementById(id).textContent;
  var url = URL.createObjectURL(new Blob([text], {type: type}));
  var a = document.createElement('a'); a.href = url; a.download = name; a.click();
  setTimeout(function(){ URL.revokeObjectURL(url); }, 1000);
}
